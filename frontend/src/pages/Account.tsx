import { Landmark } from 'lucide-react'
import { useState } from 'react'
import type { FormEvent } from 'react'
import { Link, Navigate, useSearchParams } from 'react-router-dom'
import { ErrorNotice, LoadingBlock, PageHeading, SectionHeading } from '../components/ui'
import googleLogo from '../assets/google-g.png'
import { useResource } from '../hooks/useResource'
import { useAuth } from '../hooks/useAuth'
import { api, errorText } from '../services/api'

const googleMessages: Record<string, string> = {
  pending: 'Your Google account is pending administrator approval. Continue with Google again after approval.',
  existing_account: 'An account already uses this email. Sign in with the method you originally used.',
  inactive: 'This account is inactive. Contact your workspace administrator.',
  cancelled: 'Google sign-in was cancelled. You can try again.',
  expired: 'This Google sign-in request expired or already completed. Start again.',
  failed: 'Google could not verify your sign-in. Try again.',
  unavailable: 'Google sign-in is unavailable. You can still use email and passphrase.',
}

export function SignIn({ register = false }: { register?: boolean }) {
  const auth = useAuth()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')
  const [googleBusy, setGoogleBusy] = useState(false)
  const [params, setParams] = useSearchParams()
  const google = useResource(api.googleAvailability)
  const googleStatus = params.get('google')
  if (auth.session) return <Navigate to={auth.session.user.role === 'administrator' ? '/admin' : '/'} replace />

  async function startGoogle() {
    setError('')
    setFeedback('')
    setParams({}, { replace: true })
    setGoogleBusy(true)
    try {
      const { authorization_url } = await api.startGoogle()
      window.location.assign(authorization_url)
    } catch (error) {
      setGoogleBusy(false)
      setError(errorText(error))
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || googleBusy) return
    setParams({}, { replace: true })
    const form = event.currentTarget
    const data = new FormData(form)
    setBusy(true)
    setError('')
    setFeedback('')
    try {
      const email = String(data.get('email'))
      const password = String(data.get('password'))
      if (register) {
        const result = await api.register(String(data.get('name')), email, password)
        setFeedback(result.message)
      } else auth.setSession(await api.login(email, password))
      form.reset()
    } catch (error) { setError(errorText(error)) }
    finally { setBusy(false) }
  }

  return <main className="account-screen">
      <section className="account-card auth-panel" aria-label={register ? 'Registration' : 'Sign in'}>
        <Link to="/" className="account-brand"><span className="brand-icon"><Landmark size={22} aria-hidden="true" /></span> BridgeInspect AI</Link>
        <h1>{register ? 'Register as an engineer' : 'Sign in'}</h1>
        {register && <p>An administrator reviews new account requests.</p>}
        {auth.checking ? <LoadingBlock label="Checking session" /> : <>
          {auth.expired && <p role="status">Your session ended. Sign in to continue.</p>}
          {auth.issue && !error && <ErrorNotice message={auth.issue} retry={auth.logoutFailed ? auth.logout : auth.refresh} />}
          {googleStatus && Object.hasOwn(googleMessages, googleStatus) && <p className="account-feedback" role="status">{googleMessages[googleStatus]}</p>}
          {error && <ErrorNotice message={error} />}
          {!auth.logoutFailed && <>
            <button className="account-google" type="button" disabled={busy || googleBusy || !google.data?.enabled} aria-describedby={google.data?.enabled ? undefined : 'google-status'} onClick={() => void startGoogle()}>
              <img src={googleLogo} alt="" width="20" height="20" /> {googleBusy ? 'Opening Google...' : 'Continue with Google'}
            </button>
            {!google.data?.enabled && <small id="google-status">{google.loading ? 'Checking Google sign-in…' : 'Google sign-in is unavailable. Use email and password.'}</small>}
            <div className="account-divider">or use email</div>
          </>}
          {!auth.logoutFailed && <form onSubmit={(event) => void submit(event)} className="account-form">
            {register && <label>Full name<input name="name" autoComplete="name" required minLength={2} maxLength={120} /></label>}
            <label>Email<input name="email" type="email" autoComplete="username" required maxLength={254} /></label>
            <label>Password<input name="password" type="password" autoComplete={register ? 'new-password' : 'current-password'}
              required minLength={register ? 15 : 1} maxLength={128} /></label>
            {register && <small>Use 15 to 128 characters.</small>}
            {feedback && <p role="status">{feedback}</p>}
            <button className="btn btn-primary" disabled={busy || googleBusy}>{busy ? 'Submitting…' : register ? 'Request account' : 'Sign in'}</button>
          </form>}
          <Link className="text-link" to={register ? '/login' : '/register'}>{register ? 'Back to sign in' : 'Register as an engineer'}</Link>
        </>}
      </section>
  </main>
}

export function Profile() {
  const auth = useAuth()
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const user = auth.session?.user
  if (!user) return null

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const form = event.currentTarget
    const values = new FormData(form)
    const next = String(values.get('new'))
    setMessage('')
    setError('')
    if (next !== values.get('confirm')) {
      setError('The new passphrases do not match.')
      return
    }
    setBusy(true)
    try {
      auth.setSession(await api.changePassword(String(values.get('current')), next))
      setMessage('Passphrase changed. Other sessions were signed out.')
      form.reset()
    } catch (error) { setError(errorText(error)) }
    finally { setBusy(false) }
  }

  return <div className="page-stack">
    <PageHeading title="Your account" />
    <section className="panel content-panel"><SectionHeading title={user.full_name}>{user.email} · {user.role}</SectionHeading></section>
    <section className="panel content-panel"><SectionHeading title="Change passphrase">Use 15 to 128 characters for your new passphrase.</SectionHeading>
      <form onSubmit={(event) => void submit(event)} className="account-form profile-form">
        <label>Current passphrase<input name="current" type="password" autoComplete="current-password" required maxLength={128} /></label>
        <label>New passphrase<input name="new" type="password" autoComplete="new-password" required minLength={15} maxLength={128} /></label>
        <label>Confirm passphrase<input name="confirm" type="password" autoComplete="new-password" required minLength={15} maxLength={128} /></label>
        {error && <ErrorNotice message={error} />}
        {message && <p role="status">{message}</p>}
        <button className="btn btn-primary" disabled={busy}>Change passphrase</button>
      </form>
    </section>
  </div>
}
