import DataView from '../components/DataView'
import { useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import { EmptyState, PageHeading, ProvenanceBadge, ReportField, SectionHeading, SeverityBadge } from '../components/ui'
import { useInspectionPreview } from '../hooks/useInspectionPreview'
import { useResource } from '../hooks/useResource'
import { api } from '../services/api'
import type { ComparisonFinding, InspectionComparison, InspectionSummary } from '../types/api'
import { displayDate, labelText, safeSourceUrl, shortId } from '../utils/display'
import { UploadedPreview } from './InspectionResult'
import { VisualReview, priorityTitle } from '../components/VisualReview'
import { BvdiReview } from '../components/bvdi/BvdiReview'
import { CandidateReview } from '../components/CandidateReview'
import SavedPreview from '../components/SavedPreview'

const PAGE_SIZE = 25
const optionLabel = (row: InspectionSummary) => `${row.image_filename} · ${displayDate(row.inspected_at_utc)} · ${shortId(row.inspection_id)}${row.run_kind === 'synthetic' ? ' · Synthetic' : ''}`

function Findings({ finding, side }: { finding: ComparisonFinding; side: 'A' | 'B' }) {
  const { preview } = useInspectionPreview()
  return <section className="panel content-panel" aria-label={`Findings for inspection ${side}`}>
    <SectionHeading title={`Inspection ${side}`} action={<ProvenanceBadge kind={finding.run_kind} />}>
      <Link to={`/inspections/${finding.inspection_id}`}>{finding.image_filename ?? shortId(finding.inspection_id)}</Link>
    </SectionHeading>
    {preview?.id === finding.inspection_id ? <UploadedPreview file={preview.file} synthetic={finding.run_kind === 'synthetic'} /> :
      finding.run_kind === 'model' && <SavedPreview id={finding.inspection_id} synthetic={false} />}
    <CandidateReview review={finding.target_review} screened={finding.damage_types} />
    <dl className="comparison-fields">
      <ReportField label={finding.target_review ? 'Screened damage findings' : 'Damage types'}>{finding.damage_types.map(labelText).join(', ')}</ReportField>
      {finding.target_review && <>
        <ReportField label="Trained damage checks">
          {Object.entries(finding.target_review.predictions).map(([label, answer]) => `${labelText(label)} ${labelText(answer)}`).join(' · ')}
        </ReportField>
        <ReportField label="Model-reported view quality">{labelText(finding.target_review.view_quality)}</ReportField>
        {Boolean(finding.target_review.unresolved_damage_types?.length) &&
          <ReportField label="Unresolved damage checks">{finding.target_review.unresolved_damage_types?.map(labelText).join(', ')}</ReportField>}
        {Boolean(finding.target_review.findings?.length) && <ReportField label="Provisional severity by finding">
          {finding.target_review.findings?.map((detail) => `${labelText(detail.damage_type)} ${detail.visual_severity.level}`).join(' · ')}
        </ReportField>}
      </>}
      <ReportField label="Visual severity"><SeverityBadge level={finding.level} /> {finding.visual_rationale}</ReportField>
      <ReportField label="Visible extent">{finding.visual_extent}</ReportField>
      <ReportField label="Component">{finding.bridge_component}</ReportField>
      <ReportField label="Damage location">{finding.damage_location}</ReportField>
      <ReportField label="Visible evidence">{finding.visible_evidence}</ReportField>
      <ReportField label="Uncertainty">{finding.uncertainty_reason}</ReportField>
      <ReportField label="Limitations">{finding.limitations.length > 0 && <ul>{finding.limitations.map((item) => <li key={item}>{item}</li>)}</ul>}</ReportField>
    </dl>
    <h3 className="comparison-references-heading">Engineering references</h3>
    {finding.citations.length ? <ul className="comparison-fields">{finding.citations.map((citation) => {
      const url = safeSourceUrl(citation.source_url)
      return <li key={`${citation.title}:${citation.source}:${citation.locator}`}>
        <strong>{url ? <a className="text-link" href={url} target="_blank" rel="noreferrer">{citation.title}</a> : citation.title}</strong>
        <small>{citation.source} · {citation.locator}</small><p>{citation.excerpt}</p>
      </li>
    })}</ul> : <p>{finding.reference_status === 'synthetic' ? 'Synthetic fixture. Engineering retrieval was skipped.' : 'No relevant engineering references available.'}</p>}
  </section>
}

export function ComparisonResult({ pair }: { pair: [string, string] }) {
  const load = useCallback((signal: AbortSignal) => api.compare(pair[0], pair[1], signal), [pair])
  const result = useResource(load)
  return <DataView state={result} label="Comparing inspections" empty={!result.data}>
    {result.data && <LoadedComparison pair={pair} result={{ data: result.data }} />}
  </DataView>
}

function LoadedComparison({ result, pair }: { pair: [string, string]; result: { data: InspectionComparison } }) {
  const { inspections, reason, explanation } = result.data
  const synthetic = inspections.some((finding) => finding.run_kind === 'synthetic')
  const title = priorityTitle(result.data)
  const technical = <details className="panel content-panel">
    <summary>Technical evidence and engineering references</summary>
    <div className="comparison-grid"><Findings finding={inspections[0]} side="A" /><Findings finding={inspections[1]} side="B" /></div>
  </details>
  const automated = <>
    <section className="panel content-panel" role="status" aria-label="Inspection comparison">
      <SectionHeading title={title}>{synthetic ? 'Demonstration' : 'Automated observations'} · Provisional inspection priority</SectionHeading>
      {synthetic && <p className="badge is-synthetic">Synthetic demonstration comparison</p>}
      <div className="comparison-grid">{inspections.map((item, i) =>
        <div className="screening-card" key={item.inspection_id}>
          <strong>Bridge {i + 1} · Image {i ? 'B' : 'A'}</strong>
          <p>{item.damage_types.map(labelText).join(', ') || 'No supported finding recorded'}</p>
          <div>Visual severity <SeverityBadge level={item.level} /></div>
          <small>{item.visual_rationale}</small>
        </div>)}</div>
      <div className="priority-lines">{explanation?.map((line, index) => <p key={index}>{line}</p>) ?? reason}</div>
      <p><strong>Human engineer review required.</strong> Visual screening cannot establish structural safety.</p>
    </section>
    {technical}
  </>
  return synthetic ? <>{automated}<VisualReview comparison={result.data} /></> :
    <BvdiReview key={pair.join(':')} technical={technical} comparison={result.data}>{automated}</BvdiReview>
}

export default function CompareInspections() {
  const [offset, setOffset] = useState(0)
  const [first, setFirst] = useState<InspectionSummary>()
  const [second, setSecond] = useState<InspectionSummary>()
  const [pair, setPair] = useState<[string, string]>()
  const load = useCallback((signal: AbortSignal) => api.page(PAGE_SIZE, offset, signal), [offset])
  const history = useResource(load)
  const rows = history.data?.items ?? []

  function select(id: string, side: 'A' | 'B') {
    const selection = rows.find((entry) => entry.inspection_id === id)
    if (side === 'A') setFirst(selection)
    else setSecond(selection)
    setPair(undefined)
  }

  return <div className="page-stack">
    <PageHeading title="Compare inspections" description="Select two saved reports to compare visible damage and review maintenance priority." />
    <section className="panel content-panel">
      <DataView state={history} label="Loading available inspections" empty={!history.data || history.data.total < 2}
        placeholder={<EmptyState title="Two inspections are needed" description="Create another inspection to compare the saved reports." action />}>
        <form onSubmit={(event) => {
          event.preventDefault()
          if (first && second && first.inspection_id !== second.inspection_id) setPair([first.inspection_id, second.inspection_id])
        }}>
          <div className="comparison-grid comparison-selectors">{(['A', 'B'] as const).map((side) => {
            const current = side === 'A' ? first : second
            const other = side === 'A' ? second : first
            const options = current && !rows.some((row) => row.inspection_id === current.inspection_id) ? [current, ...rows] : rows
            return <label key={side}>Inspection {side}
              <select aria-label={`Inspection ${side}`} value={current?.inspection_id ?? ''} onChange={(event) => select(event.target.value, side)}>
                <option value="">Select a saved inspection</option>
                {options.map((row) => <option key={row.inspection_id} value={row.inspection_id} disabled={row.inspection_id === other?.inspection_id}>{optionLabel(row)}</option>)}
              </select>
            </label>
          })}</div>
          <div className="inline-actions comparison-actions">
            <button className="btn btn-primary" disabled={!first || !second || first.inspection_id === second.inspection_id}>Compare</button>
            {history.data && history.data.total > PAGE_SIZE && <nav className="inline-actions" aria-label="Inspection choices pagination">
              <button type="button" className="btn btn-secondary btn-small" disabled={!offset} onClick={() => setOffset(offset - PAGE_SIZE)}>Previous page</button>
              <button type="button" className="btn btn-secondary btn-small" disabled={offset + PAGE_SIZE >= history.data.total} onClick={() => setOffset(offset + PAGE_SIZE)}>Next page</button>
            </nav>}
          </div>
        </form>
      </DataView>
    </section>
    {pair && <ComparisonResult pair={pair} />}
  </div>
}
