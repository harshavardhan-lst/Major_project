import { CandidateReview } from '../components/CandidateReview'
import { ArrowLeft, FlaskConical, Info, Printer, ShieldCheck } from 'lucide-react'
import SavedPreview from '../components/SavedPreview'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import InspectionDetails from '../components/InspectionDetails'
import ReportDownloads from '../components/ReportDownloads'
import ReviewForm from '../components/ReviewForm'
import { EmptyState, ErrorNotice, LoadingBlock, PageHeading, ReportField as Field, ReviewBadge, SectionHeading, SeverityBadge } from '../components/ui'
import { useInspectionPreview } from '../hooks/useInspectionPreview'
import { useResource } from '../hooks/useResource'
import { api } from '../services/api'
import type { Inspection, Review } from '../types/api'
import { displayDate, labelText, modeLabels } from '../utils/display'

function previewText(text: string) {
  const normalized = text.replace(/\s+/g, ' ').trim()
  if (normalized.length <= 200) return normalized
  const end = normalized.lastIndexOf(' ', 199)
  return `${normalized.slice(0, end > 140 ? end : 199)}…`
}

export function UploadedPreview({ file, synthetic }: { file: File; synthetic: boolean }) {
  const image = useRef<HTMLImageElement>(null)
  useEffect(() => {
    const url = URL.createObjectURL(file)
    if (image.current) image.current.src = url
    return () => URL.revokeObjectURL(url)
  }, [file])
  return <figure className="report-image">
    <img ref={image} alt="Uploaded bridge image" />
    <figcaption>{synthetic ? 'Submitted image · Findings refer to the synthetic fixture' : 'Submitted bridge image'}</figcaption>
  </figure>
}

export default function InspectionResult() {
  const { id } = useParams()
  return id ? <Result key={id} id={id} /> : <EmptyState title="Inspection ID missing" description="Open an inspection from history to see its report." />
}

function Result({ id }: { id: string }) {
  const load = useCallback((signal: AbortSignal) => api.inspection(id, signal), [id])
  const state = useResource(load)
  if (state.loading) return <LoadingBlock label="Loading inspection report" />
  if (state.error) return <ErrorNotice message={state.error} retry={state.retry} />
  return state.data ? <ReportView id={id} data={state.data} /> : null
}

function ReportView({ id, data }: { id: string; data: Inspection }) {
  const { preview } = useInspectionPreview()
  const [review, setReview] = useState<Review>(data.review)
  const page = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let opened: HTMLDetailsElement[] = []
    const expand = () => {
      opened = [...(page.current?.querySelectorAll<HTMLDetailsElement>('details[data-print-expand]:not([open])') ?? [])]
      opened.forEach((section) => { section.open = true })
    }
    const restore = () => {
      opened.forEach((section) => { section.open = false })
      opened = []
    }
    window.addEventListener('beforeprint', expand)
    window.addEventListener('afterprint', restore)
    return () => {
      window.removeEventListener('beforeprint', expand)
      window.removeEventListener('afterprint', restore)
    }
  }, [])
  const { report } = data
  const observation = report.vision.observation
  const synthetic = report.run_kind === 'synthetic'
  const degraded = ['unavailable', 'not_configured'].includes(report.reference_status)
  const finding = observation.visible_evidence || report.visual_severity.justification

  return <div className="page-stack report-page" ref={page}>
    <Link to="/inspections" className="text-link back-link"><ArrowLeft size={16} /> Inspection history</Link>
    <PageHeading title="Inspection report" description={displayDate(report.inspected_at_utc)}
      action={<div className="inline-actions report-actions"><ReportDownloads id={id} /><button type="button" className="btn btn-secondary" onClick={() => window.print()}><Printer size={16} /> Print</button></div>} />
    {synthetic && <div className="demo-banner report-demo" role="note"><FlaskConical size={20} aria-hidden="true" /><div>
      <strong>Synthetic inspection result</strong><span>These findings describe a generated fixture. The submitted image was validated only.</span>
    </div></div>}
    {degraded && <div className="demo-banner preview-banner report-warning" role="status"><Info size={20} aria-hidden="true" /><div>
      <strong>Engineering references unavailable</strong><span>This draft contains no retrieved engineering references.</span>
    </div></div>}
    <section className="panel content-panel summary-panel">
      <SectionHeading title="Inspection summary" action={<ReviewBadge status={review.status} />}>
        <span className="human-note"><ShieldCheck size={16} aria-hidden="true" /> Draft · Human inspector review required</span>
      </SectionHeading>
      <div className="summary-body">
        <div className="summary-findings">
          <dl className="field-grid summary-facts">
            <Field label="Visual severity"><SeverityBadge level={report.visual_severity.level} /></Field>
            <Field label="Structural component">{observation.bridge_component}</Field>
            <Field label={report.target_review ? 'Screened damage findings' : 'Damage types'}>{observation.damage_types.length > 0 && <span className="tag-list">
              {observation.damage_types.map((label) => <span className="tag" key={label}>{labelText(label)}</span>)}</span>}</Field>
            <Field label="Inference provenance">{modeLabels[report.inference_mode]} · {labelText(report.inference_provenance)}</Field>
          </dl>
          <dl className="field-grid single summary-findings-text">
            {report.target_review && <>
              <Field label="Trained damage checks">
                {Object.entries(report.target_review.predictions).map(([label, answer]) => `${labelText(label)} ${labelText(answer)}`).join(' · ')}
              </Field>
              <Field label="Model-reported view quality">{labelText(report.target_review.view_quality)}</Field>
              {Boolean(report.target_review.unresolved_damage_types?.length) &&
                <Field label="Unresolved damage checks">{report.target_review.unresolved_damage_types?.map(labelText).join(', ')}</Field>}
            </>}
            <Field label="Key findings">{previewText(finding)}</Field>
            <Field label="Suggested inspection follow-up">{report.suggested_inspection_follow_up}</Field>
          </dl>
          <CandidateReview review={report.target_review} screened={observation.damage_types} />
          {report.target_review && <p className="muted-note">Positive damage checks are model predictions and may lack supporting evidence.</p>}
          {observation.response_status === 'fallback' && <p className="muted-note">Validation fell back to an uncertain observation.</p>}
          {observation.uncertainty_reason && <p className="muted-note"><strong>Uncertainty</strong> · {previewText(observation.uncertainty_reason)}</p>}
          <p className="summary-safety">Visual severity describes the photographed area. Assess structural safety and maintenance priority through engineering review.</p>
          <p className="muted-note">Inspection ID <code>{report.inspection_id}</code></p>
        </div>
        {preview?.id === id ? <UploadedPreview key={id} file={preview.file} synthetic={synthetic} /> :
          <SavedPreview id={id} synthetic={synthetic} />}
      </div>
    </section>
    <InspectionDetails report={report} />
    <ReviewForm id={id} initial={data.review} onSaved={setReview} />
  </div>
}
