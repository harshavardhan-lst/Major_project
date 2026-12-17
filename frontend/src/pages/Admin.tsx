import { useCallback, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { EmptyState, ErrorNotice, LoadingBlock, PageHeading, SectionHeading } from '../components/ui'
import { useAuth } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { useSystem } from '../hooks/useSystem'
import { api, errorText } from '../services/api'
import type { LegacyRecord, SecurityEvent, UserProfile } from '../types/api'
import { displayDate, labelText } from '../utils/display'

const PAGE = 30
type Scope = 'accounts' | 'audit' | 'legacy'
interface AdminPage { users: UserProfile[]; events: SecurityEvent[]; legacy: LegacyRecord[] }

function Section({ title, children }: { title: string; children: ReactNode }) {
  return <section className="panel content-panel"><SectionHeading title={title} />{children}</section>
}

export default function Admin() {
  const auth = useAuth()
  const system = useSystem()
  const [scope, setScope] = useState<Scope>('accounts')
  const [offset, setOffset] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const load = useCallback((signal: AbortSignal): Promise<AdminPage> => {
    if (scope === 'accounts') return api.users(offset, signal).then((users) => ({ users, events: [], legacy: [] }))
    if (scope === 'audit') return api.audit(offset, signal).then((events) => ({ users: [], events, legacy: [] }))
    return api.legacy(offset, signal).then((legacy) => ({ users: [], events: [], legacy }))
  }, [offset, scope])
  const data = useResource(load)

  async function change(user: UserProfile, operation: 'status' | 'role') {
    if (busy) return
    const update = operation === 'status' ? { status: user.status === 'active' ? 'inactive' as const : 'active' as const }
      : { role: user.role === 'administrator' ? 'engineer' as const : 'administrator' as const }
    setBusy(true)
    setError('')
    setMessage('')
    try {
      await api.updateAccount(user.user_id, update)
      setMessage('Account updated.')
      data.retry()
    } catch (error) { setError(errorText(error)) }
    finally { setBusy(false) }
  }

  async function assign(event: FormEvent<HTMLFormElement>, id: string) {
    event.preventDefault()
    if (busy) return
    const engineer = String(new FormData(event.currentTarget).get('engineer')).trim()
    setBusy(true)
    setError('')
    setMessage('')
    try {
      await api.assignLegacy(id, engineer)
      setMessage('Ownership assigned.')
      data.retry()
    } catch (error) { setError(errorText(error)) }
    finally { setBusy(false) }
  }

  const count = data.data ? data.data.users.length + data.data.events.length + data.data.legacy.length : 0
  return <div className="page-stack">
    <PageHeading title="Administration" description="Review account access, security events, and unassigned inspection records." />
    <Section title="Service readiness"><p>{system.info ? labelText(system.info.readiness.status) : system.infoError ?? 'Checking services…'}</p></Section>
    <div className="segmented" aria-label="Administration section">
      {([['accounts', 'Accounts'], ['audit', 'Security events'], ['legacy', 'Unassigned records']] as const).map(([id, label]) =>
        <button key={id} type="button" aria-pressed={scope === id} onClick={() => { setScope(id); setOffset(0); setMessage(''); setError('') }}>{label}</button>)}
    </div>
    <Section title={scope === 'accounts' ? 'User accounts' : scope === 'audit' ? 'Security events' : 'Unassigned inspections'}>
      {error && <ErrorNotice message={error} />}
      {message && <p role="status">{message}</p>}
      {data.loading && <LoadingBlock label="Loading administration records" />}
      {data.error && <ErrorNotice message={data.error} retry={data.retry} />}
      {data.data && count === 0 && <EmptyState title="No records on this page" description="Choose another page or section." />}
      {data.data?.users.map((user) => <article className="admin-row" key={user.user_id}>
        <div><strong>{user.full_name}</strong><p>{user.email} · {labelText(user.role)} · {labelText(user.status)}</p><code>{user.user_id}</code></div>
        {auth.session?.user.user_id !== user.user_id && <div className="inline-actions">
          <button className="btn btn-secondary btn-small" type="button" disabled={busy} onClick={() => void change(user, 'status')}>
            {user.status === 'active' ? 'Deactivate' : 'Activate'}
          </button>
          {user.status === 'active' && <button className="btn btn-secondary btn-small" type="button" disabled={busy} onClick={() => void change(user, 'role')}>
            {user.role === 'administrator' ? 'Make engineer' : 'Make administrator'}
          </button>}
        </div>}
      </article>)}
      {data.data?.events.map((event) => <article className="admin-row" key={event.event_id}>
        <div><strong>{labelText(event.event_type)} · {labelText(event.outcome)}</strong><p>{displayDate(new Date(event.at * 1000).toISOString())}</p>
          <p>Actor {event.actor_id ?? 'anonymous'} {event.target_user_id && `· Account ${event.target_user_id}`}</p>
          {event.inspection_id && <p>Inspection {event.inspection_id}</p>}<code>{event.request_id}</code></div>
      </article>)}
      {data.data?.legacy.map((item) => <article className="admin-row" key={item.inspection_id}>
        <div><strong>{item.inspection_id}</strong><p>{displayDate(item.inspected_at_utc)}</p></div>
        <form className="account-form" onSubmit={(event) => void assign(event, item.inspection_id)}>
          <label>Active engineer ID<input name="engineer" required maxLength={36} /></label>
          <button className="btn btn-secondary btn-small" disabled={busy}>Assign record</button>
        </form>
      </article>)}
      <div className="inline-actions">
        <button className="btn btn-secondary btn-small" type="button" disabled={offset === 0 || data.loading} onClick={() => setOffset(offset - PAGE)}>Previous page</button>
        <button className="btn btn-secondary btn-small" type="button" disabled={count < PAGE || data.loading} onClick={() => setOffset(offset + PAGE)}>Next page</button>
      </div>
    </Section>
  </div>
}
