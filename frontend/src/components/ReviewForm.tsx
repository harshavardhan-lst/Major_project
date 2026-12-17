import { Check, Save } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { api, errorText } from '../services/api'
import type { Review, ReviewStatus } from '../types/api'
import { displayDate, reviewLabels } from '../utils/display'
import { useResource } from '../hooks/useResource'
import { BusyLabel, Disclosure, ErrorNotice, LoadingBlock, SectionHeading } from './ui'

function ReviewHistory({ id }: { id: string }) {
  const [offset, setOffset] = useState(0)
  const load = useCallback((signal: AbortSignal) => api.reviewHistory(id, offset, signal), [id, offset])
  const history = useResource(load)
  if (history.loading) return <LoadingBlock label="Loading review history" />
  if (history.error) return <ErrorNotice message={history.error} retry={history.retry} />
  if (!history.data) return null
  return <>
    {history.data.length ? <ol className="review-history-list">{history.data.slice(0, 20).map((entry) =>
      <li key={entry.review_id}><strong>{reviewLabels[entry.status]}</strong> · {displayDate(entry.updated_at_utc)}
        <p>{entry.notes || 'No notes recorded.'}</p></li>)}</ol>
      : <p>No review edits on this page.</p>}
    {(offset > 0 || history.data.length > 20) && <div className="inline-actions">
      <button type="button" className="btn btn-secondary btn-small" disabled={offset === 0} onClick={() => setOffset(offset - 20)}>Newer edits</button>
      <button type="button" className="btn btn-secondary btn-small" disabled={history.data.length <= 20} onClick={() => setOffset(offset + 20)}>Older edits</button>
    </div>}
  </>
}

export default function ReviewForm({ id, initial, onSaved }: { id: string; initial: Review; onSaved: (review: Review) => void }) {
  const [saved, setSaved] = useState(initial)
  const [status, setStatus] = useState(initial.status)
  const [notes, setNotes] = useState(initial.notes)
  const [pending, setPending] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [historyOpen, setHistoryOpen] = useState(false)
  const dirty = status !== saved.status || notes !== saved.notes

  useEffect(() => {
    if (!dirty) return
    const unload = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = true }
    const confirmNavigation = (event: MouseEvent) => {
      if (!(event.target instanceof Element) || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      const link = event.target.closest<HTMLAnchorElement>('a[href]')
      const leaves = event.target.closest('[data-leaves-inspection]') ||
        (link && !link.target && link.origin === location.origin && link.pathname !== location.pathname)
      if (leaves && !window.confirm('Leave without saving your engineer review?')) {
        event.preventDefault()
        event.stopPropagation()
      }
    }
    window.addEventListener('beforeunload', unload)
    document.addEventListener('click', confirmNavigation, true)
    return () => {
      window.removeEventListener('beforeunload', unload)
      document.removeEventListener('click', confirmNavigation, true)
    }
  }, [dirty])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending || !dirty) return
    setPending(true); setError(''); setMessage('')
    try {
      const updated = await api.updateReview(id, { status, notes })
      setSaved(updated); setStatus(updated.status); setNotes(updated.notes); setMessage('Engineer review saved.')
      onSaved(updated)
    } catch (error) { setError(errorText(error)) }
    finally { setPending(false) }
  }

  return <section className="panel content-panel" id="engineer-review">
    <SectionHeading title="Engineer review">
      {saved.updated_at_utc ? `Updated ${displayDate(saved.updated_at_utc)}` : 'Awaiting engineer review'}
    </SectionHeading>
    <form className="review-form" onSubmit={(event) => void submit(event)}>
      <label>Review status<select value={status} onChange={(event) => setStatus(event.target.value as ReviewStatus)} disabled={pending}>
        {Object.entries(reviewLabels).map(([key, value]) => <option key={key} value={key}>{value}</option>)}
      </select></label>
      <label>Review notes<textarea rows={4} value={notes} maxLength={4000} disabled={pending}
        placeholder="Record your findings or follow-up for this inspection." onChange={(event) => setNotes(event.target.value)} /></label>
      {error && <ErrorNotice message={error} />}
      <div className="review-footer"><p role="status">{dirty ? 'Unsaved changes' : message && <><Check size={16} /> {message}</>}</p>
        <button className="btn btn-primary" disabled={pending || !dirty}>
          {pending ? <BusyLabel>Saving…</BusyLabel> : <><Save size={16} /> Save review</>}
        </button>
      </div>
    </form>
    <div className="screen-review-history"><Disclosure title="Review history" print={false} onToggle={(event) => setHistoryOpen(event.currentTarget.open)}>
      {historyOpen && <ReviewHistory id={id} key={saved.updated_at_utc ?? 'initial'} />}
    </Disclosure></div>
    <div className="print-only"><p>Review status · {reviewLabels[saved.status]}</p><p className="print-review-notes">{saved.notes || 'No review notes recorded.'}</p></div>
  </section>
}
