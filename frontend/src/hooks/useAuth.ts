import { createContext, useContext } from 'react'
import type { SessionInfo } from '../types/api'

export interface AuthState {
  session?: SessionInfo
  checking: boolean
  expired: boolean
  issue?: string
  logoutFailed: boolean
  refresh: () => void
  setSession: (session: SessionInfo) => void
  logout: () => Promise<void>
}

export const AuthContext = createContext<AuthState | null>(null)

export function useAuth() {
  const auth = useContext(AuthContext)
  if (!auth) throw new Error('An authentication provider is required.')
  return auth
}
