import { useCallback, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { AuthContext } from '../hooks/useAuth'
import { ApiError, api, errorText, sessionExpired, setCsrfToken } from '../services/api'
import type { SessionInfo } from '../types/api'

export default function AuthProvider({ children }: { children: ReactNode }) {
  const [session, updateSession] = useState<SessionInfo>()
  const [checking, setChecking] = useState(true)
  const [expired, setExpired] = useState(false)
  const [revision, setRevision] = useState(0)
  const [issue, setIssue] = useState<string>()
  const [logoutFailed, setLogoutFailed] = useState(false)

  const setSession = useCallback((current: SessionInfo) => {
    setCsrfToken(current.csrf_token)
    updateSession(current)
    setExpired(false)
    setIssue(undefined)
    setChecking(false)
  }, [])

  const clear = useCallback(() => {
    setCsrfToken()
    updateSession(undefined)
  }, [])

  useEffect(() => () => setCsrfToken(), [])

  useEffect(() => {
    const controller = new AbortController()
    api.me(controller.signal).then((value) => {
      if (!controller.signal.aborted) setSession(value)
    }, (error: unknown) => {
      if (controller.signal.aborted) return
      clear()
      setChecking(false)
      if (!(error instanceof ApiError && error.status === 401)) setIssue(errorText(error))
    })
    return () => controller.abort()
  }, [clear, revision, setSession])

  useEffect(() => {
    function expire() {
      clear()
      setExpired(true)
    }
    window.addEventListener(sessionExpired, expire)
    const timer = session ? window.setTimeout(expire, Math.max(0, session.expires_at * 1000 - Date.now())) : undefined
    return () => {
      window.removeEventListener(sessionExpired, expire)
      clearTimeout(timer)
    }
  }, [clear, session])

  async function logout() {
    updateSession(undefined)
    setChecking(true)
    setIssue(undefined)
    setLogoutFailed(false)
    try {
      await api.logout()
      clear()
      setExpired(false)
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) clear()
      else {
        setLogoutFailed(true)
        setIssue('The server could not confirm sign-out. Retry when the connection is available.')
      }
    } finally {
      setChecking(false)
    }
  }

  function refresh() {
    setIssue(undefined)
    setChecking(true)
    setRevision((value) => value + 1)
  }

  return <AuthContext.Provider value={{ session, checking, expired, issue, logoutFailed, refresh, setSession, logout }}>
    {children}
  </AuthContext.Provider>
}
