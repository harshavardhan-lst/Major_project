import { createContext, useContext, useEffect, useState } from 'react'
import { api, errorText } from '../services/api'
import type { Health, SystemInfo } from '../types/api'

export interface SystemContextValue {
  info?: SystemInfo
  health?: Health
  loading: boolean
  apiNotConnected?: boolean
  healthError?: string
  infoError?: string
  refresh: () => void
}

export const SystemContext = createContext<SystemContextValue>({ loading: true, refresh: () => undefined })
export const useSystem = () => useContext(SystemContext)

const WARMUP_WAIT_MS = 90_000

export function useSystemInfo() {
  const [revision, setRevision] = useState(0)
  const [state, setState] = useState<{ revision: number; data?: SystemInfo; error?: string; expired?: boolean }>()
  useEffect(() => {
    const controller = new AbortController()
    const started = performance.now()
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      try {
        const data = await api.system(controller.signal)
        if (controller.signal.aborted) return
        const warming = data.readiness.status === 'initializing' || data.knowledge.status === 'initializing'
        const remaining = WARMUP_WAIT_MS - (performance.now() - started)
        setState({ revision, data, expired: warming && remaining <= 0 })
        if (warming && remaining > 0) timer = setTimeout(poll, Math.min(2_000, remaining))
      } catch (error) {
        if (!controller.signal.aborted) setState({ revision, error: errorText(error) })
      }
    }
    void poll()
    return () => { clearTimeout(timer); controller.abort() }
  }, [revision])
  const current = state?.revision === revision ? state : undefined
  return { ...current, loading: !current, retry: () => setRevision((value) => value + 1) }
}
