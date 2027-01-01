import { useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, ApiError } from '../services/api'
import { useAuth } from './useAuth'
import { useResource } from './useResource'
import DataView from '../components/DataView'
import { displayDate, shortId } from '../utils/display'

// Store only a tab-local return marker. Never guess report identity from a filename.
export function useSubmission() {
  const { session } = useAuth()
  const marker = 'inspection-pending-' + session?.user.user_id
  const [check, setCheck] = useState(() => {
    try { return !!sessionStorage.getItem(marker) } catch { return false }
  })
  async function submit(file: File, signal: AbortSignal, key: string, timeout: number | undefined,
                        show: (stage: string) => void) {
    try { sessionStorage.setItem(marker, key) } catch { /* storage may be blocked */ }
    function clearMarker() {
      try {
        if (sessionStorage.getItem(marker) === key) sessionStorage.removeItem(marker)
      } catch { /* Continue without storage. */ }
    }
    const polling = new AbortController()
    let timer: number
    async function poll() {
      try {
        const { stage } = await api.progress(key, polling.signal)
        if (stage && !signal.aborted && !polling.signal.aborted) show(stage)
      } catch { /* Progress failures must not cancel the inspection. */ }
      if (!signal.aborted && !polling.signal.aborted) timer = window.setTimeout(poll, 1000)
    }
    timer = window.setTimeout(poll, 1000)
    try {
      const inspection = await api.create(file, signal, key, timeout)
      const id = inspection?.report?.inspection_id
      if (typeof id !== 'string' || !/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id)) {
        throw new ApiError('The backend returned an unexpected response.', 'invalid_response')
      }
      clearMarker()
      setCheck(false)
      return inspection
    } catch (error) {
      // The API returns this failure before saving, including a paging guard stop.
      // Other 5xx responses can leave the outcome unknown (e.g. a proxy timeout).
      const stopped = error instanceof ApiError && error.status === 503 && error.code === 'inference_unavailable'
      const unresolved = signal.aborted || !(error instanceof ApiError) || !error.status ||
        (error.status >= 500 && !stopped) || error.code === 'inspection_in_progress' ||
        error.code === 'invalid_response'
      if (!unresolved) clearMarker()
      setCheck(unresolved)
      throw error
    } finally {
      clearTimeout(timer)
      polling.abort()
    }
  }
  return { submit, recovery: check ? <RecentReports /> : null }
}

function RecentReports() {
  const recent = useResource(useCallback((signal: AbortSignal) => api.page(5, 0, signal), []))
  return <section className="panel content-panel">
    <h2>Check recent reports before retrying</h2>
    <DataView state={recent} label="Checking history" empty={!recent.data?.items.length}
      placeholder={<p>No saved reports yet. The server may still be processing.</p>}>
      {recent.data?.items.map(row => <p key={row.inspection_id}><Link className="text-link"
        to={'/inspections/' + row.inspection_id}>{shortId(row.inspection_id)} · {displayDate(row.inspected_at_utc)}</Link></p>)}
    </DataView>
    <Link className="text-link" to="/inspections">Check full history</Link>
  </section>
}
