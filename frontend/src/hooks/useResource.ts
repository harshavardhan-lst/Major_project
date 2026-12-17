import { useEffect, useState } from 'react'
import { ApiError, errorText } from '../services/api'

type LoadState<T> = { data?: T; error?: string; errorCode?: string; loading: boolean }

export function useResource<T>(load: (signal: AbortSignal) => Promise<T>) {
  const [revision, setRevision] = useState(0)
  const [result, setResult] = useState<{ load: typeof load; revision: number; state: LoadState<T> }>()
  useEffect(() => {
    const controller = new AbortController()
    load(controller.signal).then(
      (data) => { if (!controller.signal.aborted) setResult({ load, revision, state: { data, loading: false } }) },
      (error: unknown) => {
        if (!controller.signal.aborted) setResult({ load, revision, state: {
          error: errorText(error), errorCode: error instanceof ApiError ? error.code : undefined, loading: false,
        } })
      },
    )
    return () => controller.abort()
  }, [load, revision])
  const state: LoadState<T> = result?.load === load && result.revision === revision ? result.state : { loading: true }
  return { ...state, retry: () => setRevision((value) => value + 1) }
}
