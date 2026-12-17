import { Filter, Plus, Search } from 'lucide-react'
import { useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import InspectionTable from '../components/InspectionTable'
import { EmptyState, ErrorNotice, LoadingBlock, PageHeading, SectionHeading } from '../components/ui'
import { useResource } from '../hooks/useResource'
import { api } from '../services/api'
import type { InferenceMode, ReviewStatus, RunKind, Severity } from '../types/api'
import { modeLabels, reviewLabels, severityOrder } from '../utils/display'

const PAGE_SIZE = 20

export default function History() {
  const [query, setQuery] = useState('')
  const [severity, setSeverity] = useState<Severity | ''>('')
  const [mode, setMode] = useState<RunKind | InferenceMode | ''>('')
  const [review, setReview] = useState<ReviewStatus | ''>('')
  const [offset, setOffset] = useState(0)
  const search = query.trim()
  const load = useCallback((signal: AbortSignal) => api.page(PAGE_SIZE, offset, signal, {
    search, severity: severity || undefined, review_status: review || undefined,
    ...(mode === 'model' || mode === 'synthetic' ? { run_kind: mode } : { inference_mode: mode || undefined }),
  }), [offset, search, severity, mode, review])
  const source = useResource(load)
  const rows = source.data?.items ?? []
  const total = source.data?.total ?? 0
  return <div className="page-stack">
    <PageHeading title="Inspection history" description="Open independent inspection records, review findings, and download reports."
      action={<Link to="/inspections/new" className="btn btn-primary"><Plus size={18} /> New inspection</Link>} />
    <section className="panel content-panel">
      <SectionHeading title="Saved inspections">{source.data && `${total} matching records`}</SectionHeading>
      <div className="history-filters">
        <label className="search-field"><Search size={17} /><input type="search" aria-label="Search inspections" placeholder="Search by ID, image or damage" maxLength={160} value={query} onChange={(e) => { setQuery(e.target.value); setOffset(0) }} /></label>
        <div className="filter-group"><Filter size={16} />
          <select aria-label="Filter by severity" value={severity} onChange={(e) => { setSeverity(e.target.value as Severity | ''); setOffset(0) }}><option value="">All severities</option>{severityOrder.map((level) => <option key={level}>{level}</option>)}</select>
          <select aria-label="Filter by inference mode" value={mode} onChange={(e) => { setMode(e.target.value as typeof mode); setOffset(0) }}><option value="">All modes</option><option value="synthetic">Synthetic</option><option value="model">All model inference</option><option value="local_cpu_validation">{modeLabels.local_cpu_validation}</option><option value="hosted_cuda">{modeLabels.hosted_cuda}</option><option value="remote_gpu">{modeLabels.remote_gpu}</option><option value="remote_finetuned">{modeLabels.remote_finetuned}</option></select>
          <select aria-label="Filter by review status" value={review} onChange={(e) => { setReview(e.target.value as ReviewStatus | ''); setOffset(0) }}><option value="">All reviews</option>{Object.entries(reviewLabels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select>
        </div>
      </div>
      {source.loading ? <LoadingBlock label="Loading history" /> :
        source.errorCode === 'api_not_connected' ? <EmptyState title="Inspection history unavailable" description="Connect the inspection backend to load saved reports." /> :
        source.error ? <ErrorNotice message={source.error} retry={source.retry} /> :
        rows.length > 0 ? <InspectionTable records={rows} downloads /> :
          search || severity || mode || review || offset > 0 ? <EmptyState title="No matching inspections" description="Change your search or filters to see other records." /> :
            <EmptyState title="No inspections yet" description="Analyze an image to create your first saved inspection report." action />}
      {source.data && (offset > 0 || total > PAGE_SIZE) && <nav className="inline-actions history-pagination" aria-label="History pagination">
        <button type="button" className="btn btn-secondary btn-small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous page</button>
        <span>{rows.length ? `${offset + 1}–${offset + rows.length} of ${total}` : 'Page unavailable'}</span>
        <button type="button" className="btn btn-secondary btn-small" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>Next page</button>
      </nav>}
    </section>
  </div>
}
