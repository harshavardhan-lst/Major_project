import { useCallback, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { useResource } from '../../hooks/useResource'
import { api, ApiError, errorText } from '../../services/api'
import type { ComparisonFinding, InspectionComparison } from '../../types/api'
import { damageClasses, type BvdiInputs, type BvdiResult, type Diagnostics, type Pair, type Photo, type SavedBvdi } from '../../types/bvdi'
import { displayDate, labelText, shortId } from '../../utils/display'
import { VisualReview } from '../VisualReview'
import DataView from '../DataView'
import { ErrorNotice, SeverityBadge } from '../ui'
import { ComparisonPrint } from './ComparisonPrint'
import { DiagnosticViewer } from './DiagnosticViewer'
import { Screening } from './Screening'
import { EvidenceLinks, EvidenceOrder, PhotoEstimate, prepareDraft } from './EvidenceOrder'
import { description, intervalText, newFinding, Observations } from './Observations'
import './bvdi.css'

const sides = ['A', 'B'] as const
const recommendations = {
  A_FIRST: 'Bridge A — Earlier inspection recommended',
  B_FIRST: 'Bridge B — Earlier inspection recommended',
  EQUAL: 'Equivalent visual inspection priority',
  INSUFFICIENT: 'Insufficient evidence — Engineer review required',
}

function withoutMasks(report: ComparisonFinding): Diagnostics {
  const predictions = report.target_review?.predictions
  return {
    suggested: damageClasses.filter(name => predictions?.[name] === 'yes' || predictions?.[name] === 'uncertain' ||
      report.target_review?.unresolved_damage_types?.includes(name)),
    supported: report.damage_types.filter(name => damageClasses.some(item => item === name)),
    component: report.bridge_component, location: report.damage_location,
    diagnostic: null, status: 'diagnostics could not be loaded',
  }
}

async function loadReview(reports: Pair<ComparisonFinding>, signal: AbortSignal) {
  const [first, second, latest] = await Promise.allSettled([
    api.diagnostics(reports[0].inspection_id, signal),
    api.diagnostics(reports[1].inspection_id, signal),
    api.savedBvdi(reports[0].inspection_id, reports[1].inspection_id, signal),
  ])
  const missing = (result: PromiseSettledResult<unknown>) =>
    result.status === 'rejected' && result.reason instanceof ApiError && result.reason.status === 404
  if (missing(first) && missing(second) && (missing(latest) || (latest.status === 'fulfilled' && !latest.value))) return null
  if (latest.status === 'rejected' && !missing(latest)) throw latest.reason
  const saved = latest.status === 'fulfilled' ? latest.value : null
  if (saved && reports.some((report, i) => report.inspection_id !== saved.inputs.photos[i].inspection_id)) {
    throw new Error('The saved review does not match the selected inspection order.')
  }
  const diagnostics: Pair<Diagnostics> = [
    first.status === 'fulfilled' ? first.value : withoutMasks(reports[0]),
    second.status === 'fulfilled' ? second.value : withoutMasks(reports[1]),
  ]
  return { diagnostics, saved }
}

type Props = { comparison: InspectionComparison; children: ReactNode; technical?: ReactNode }

export function BvdiReview({ comparison, children, technical }: Props) {
  const [formal, setFormal] = useState(false)
  const load = useCallback((signal: AbortSignal) => loadReview(comparison.inspections, signal), [comparison])
  const review = useResource(load)
  if (comparison.visual_screening && !formal) {
    if (review.loading && !review.data) return <p role="status">Loading photo screening…</p>
    return <>
      <Screening value={comparison.visual_screening} reports={comparison.inspections}
        diagnostics={review.data?.diagnostics ?? [withoutMasks(comparison.inspections[0]), withoutMasks(comparison.inspections[1])]} />
      <button type="button" className="btn btn-secondary" onClick={() => setFormal(true)}>Open engineering assessment</button>
    </>
  }
  return <>
    {formal && <button type="button" className="btn btn-secondary" onClick={() => setFormal(false)}>Back to photo screening</button>}
    {comparison.screening_error && <p role="alert">{comparison.screening_error}</p>}
    <DataView label="Loading candidate regions and saved review"
      state={{ ...review, error: review.error && 'BVDI review unavailable. ' + review.error }}
      empty={!review.data} placeholder={<>{children}<VisualReview comparison={comparison} /></>}>
      {review.data && <Workspace comparison={comparison} technical={technical} {...review.data}>{children}</Workspace>}
    </DataView>
    {(review.loading || review.error) && children}
  </>
}

function initialize(reports: Pair<ComparisonFinding>, diagnostics: Pair<Diagnostics>, saved: SavedBvdi | null) {
  function photo(i: number): Photo {
    const previous = saved?.inputs.photos[i]
    const { suggested, supported } = diagnostics[i]
    const missing = damageClasses.filter(name => (suggested.includes(name) || supported.includes(name)) &&
      !previous?.findings.some(item => item.damage === name))
    if (previous && !missing.length) return previous
    return {
      inspection_id: reports[i].inspection_id, visibility: previous?.visibility ?? 'unknown',
      findings: [
        ...(previous?.findings ?? []).map(item => ({ ...item, confirmed: false })),
        ...missing.map(name => newFinding(sides[i], name)),
      ],
    }
  }
  const photos: Pair<Photo> = [photo(0), photo(1)]
  const restored = saved && photos.every((item, i) => item === saved.inputs.photos[i]) ? saved : null
  const inputs: BvdiInputs = { photos, comparable: restored?.inputs.comparable ?? false,
    confirmed: restored?.inputs.confirmed ?? false, save: false }
  return { inputs, restored }
}

function downloadComparison(result: BvdiResult, reports: Pair<ComparisonFinding>, diagnostics: Pair<Diagnostics>) {
  const data = {
    schema: 'bridgeinspect-comparison-v1', provisional: true, requires_engineer_approval: true,
    assessment: result, inspections: reports,
    candidates: diagnostics.map(info => info.diagnostic?.classes ?? null),
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = 'BridgeInspect_comparison.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Workspace({ comparison, diagnostics, saved, children, technical }: Props & {
  diagnostics: Pair<Diagnostics>; saved: SavedBvdi | null
}) {
  const reports = comparison.inspections
  const [initial] = useState(() => initialize(reports, diagnostics, saved))
  const [inputs, setInputs] = useState(initial.inputs)
  const [stored, setStored] = useState<BvdiResult | null>(initial.restored)
  const [saving, setSaving] = useState(false)
  const [draft, setDraft] = useState<Pair<Photo>>()
  const [saveError, setSaveError] = useState('')
  const { comparable, confirmed } = inputs
  // Preserve the original comparison request until the engineer actually edits a photo.
  const photos = draft && inputs.photos === initial.inputs.photos ? draft : inputs.photos
  const reviewed = photos.every(photo => photo.findings.every(item => item.confirmed))

  // Key the response to the exact inputs. A changed observation hides the old result
  // immediately, even while the next request is still waiting for typing to stop.
  const calculate = useCallback(async (signal: AbortSignal) => {
    if (stored) return stored
    await new Promise<void>(resolve => {
      const timer = window.setTimeout(resolve, 220)
      signal.addEventListener('abort', () => { window.clearTimeout(timer); resolve() }, { once: true })
    })
    signal.throwIfAborted()
    const response = await api.bvdi(inputs, signal)
    signal.throwIfAborted()
    if (response.preliminary && !saved && inputs === initial.inputs) {
      const [a, b] = response.preliminary.cards
      const prepared: Pair<Photo> = [prepareDraft(inputs.photos[0], a), prepareDraft(inputs.photos[1], b)]
      if (prepared.some(p => p.findings.some(f => f.presence === 'present'))) setDraft(prepared)
    }
    return response
  }, [inputs, stored, initial, saved])
  const preview = useResource(calculate)
  const result = stored ?? preview.data
  const order = result?.preliminary

  function edit(change: Partial<BvdiInputs>) {
    setStored(null)
    setSaveError('')
    setInputs({ ...inputs, confirmed: false, ...change })
  }

  async function save() {
    if (!result || !confirmed || !reviewed || saving || stored) return
    setSaving(true)
    setSaveError('')
    try {
      const response = await api.bvdi({ ...inputs, save: true })
      if (!response.saved) throw new Error('The assessment was not saved. Try again.')
      setStored(response)
    } catch (error) { setSaveError(errorText(error)) }
    finally { setSaving(false) }
  }

  const status = stored ? 'Saved review' : confirmed ? 'Confirmed · Unsaved' : 'Awaiting engineering confirmation'
  const eligible = reviewed && comparable && confirmed
  return <section className="bv-review page-stack" aria-label="Engineer-assisted BVDI assessment">
    <header className="bv-row">
      <div><h2>Engineer-assisted BVDI assessment</h2>
        <p>Bridge Visual Damage Index · Provisional research rubric for visual inspection</p></div>
      <strong className="bv-status">{status}</strong>
    </header>
    {result && <div className="inline-actions bv-actions">
      <button className="btn btn-primary" onClick={() => window.print()}>Print / Save PDF</button>
      <button className="btn btn-secondary" onClick={() => downloadComparison(result, reports, diagnostics)}>Download comparison JSON</button>
    </div>}
    {order && result && <>
      <PhotoEstimate value={order} />
      <EvidenceOrder value={order} />
      {order.field_check && <div className="bv-row">
        <strong>Bridge {order.field_check.side} &middot; {order.field_check.question}</strong>
        <button type="button" className="btn btn-secondary" onClick={() => {
          const group = document.querySelector<HTMLElement>(
            `[data-finding="${order.field_check?.side}_exposed_reinforcement"]`)
          const section = group?.closest('details')
          if (section) section.open = true
          group?.querySelector<HTMLElement>('[data-check="presence"]')?.focus()
        }}>Verify or correct observations</button>
      </div>}
      <ComparisonPrint order={order} result={result} inputs={inputs} diagnostics={diagnostics} />
    </>}
    {saved && !initial.restored && <p className="bv-note">New suggestions need review. Prior confirmations have been cleared for the affected photo.</p>}
    <div className="comparison-grid">
      {reports.map((report, i) => {
        const info = diagnostics[i]
        const assessment = result?.photos[i]
        return <article key={report.inspection_id} className="panel content-panel bv-photo" aria-label={`Bridge ${sides[i]}`}>
          <header className="bv-row"><h3>Bridge {sides[i]}</h3>
            <Link to={`/inspections/${report.inspection_id}`}>{report.image_filename ?? shortId(report.inspection_id)}</Link>
          </header>
          <DiagnosticViewer id={report.inspection_id} side={sides[i]} info={info} />
          <div className="bv-auto">
            <strong>Automated observations</strong>
            <p>Screened findings · {info.supported.map(labelText).join(', ') || 'None recorded'}</p>
            {info.suggested.some(k => !info.supported.includes(k)) && <p>Unresolved · {info.suggested.filter(k => !info.supported.includes(k)).map(labelText).join(', ')}</p>}
            {(info.component || info.location) && <p>Model location · {[info.component, info.location].filter(Boolean).join(' · ')}</p>}
          </div>
          {order && <EvidenceLinks card={order.cards[i]} />}
          <div className="bv-row"><strong>Provisional severity</strong>
            {assessment ? <SeverityBadge level={assessment.grade} /> : 'Pending'}</div>
          {assessment?.interval && <p>Severity interval · {intervalText(assessment.interval)}</p>}
          <p>{!photos[i].findings.length ? 'No findings entered' :
            photos[i].findings.every(item => item.confirmed) ? 'Observations reviewed' : 'Review pending'}
            {assessment && (!order || confirmed) && (assessment.missing.length ? ' · Missing ' + assessment.missing.join(', ') : ' · Evidence complete')}</p>
        </article>
      })}
    </div>
    <details className="panel content-panel bv-automated">
      <summary>Automated observations and engineering references</summary>
      <div className="page-stack">{order || preview.loading ? technical : children}</div>
    </details>
    <div><h2>Guided engineering confirmation</h2>
      {draft && !confirmed && <p className="bv-note">AI-generated draft. Screened findings were filled in for review.
        No observations are confirmed automatically. Choose Unresolved if you cannot determine presence.</p>}
      <p>Check each photo independently. Localized means one area, distributed means separate areas and widespread means much of the visible surface. Leave unclear details unknown.</p></div>
    <fieldset className="comparison-grid" disabled={saving}>
      {photos.map((photo, i) => <Observations key={photo.inspection_id} photo={photo} side={sides[i]} report={reports[i]}
        info={diagnostics[i]} confirmed={confirmed} result={result?.photos[i]}
        update={next => edit({ photos: i === 0 ? [next, photos[1]] : [photos[0], next] })} />)}
    </fieldset>
    <section className="panel content-panel bv-results">
      <h2>Provisional BVDI results</h2>
      <fieldset className="bv-checks" disabled={saving}>
        <label className="confirm-observations"><input type="checkbox" checked={comparable}
          onChange={event => edit({ comparable: event.target.checked })} />These views are comparable.</label>
        <label className="confirm-observations"><input type="checkbox" checked={confirmed} disabled={!reviewed}
          onChange={event => edit({ confirmed: event.target.checked })} />I confirm this assessment and its limitations.</label>
        {!reviewed && <p>Review the observations for each bridge before confirming the assessment.</p>}
      </fieldset>
      {preview.error && <ErrorNotice message={preview.error} retry={preview.retry} />}
      <div role="status" aria-label="Comparative recommendation">
        {!result && preview.loading && <p>Calculating BVDI…</p>}
        {result && <>
          <div className="comparison-grid">
            {result.photos.map((photo, i) => <div className="bv-grade bv-row" key={sides[i]}>
              <strong>Bridge {sides[i]}</strong><SeverityBadge level={photo.grade} />
              <span>Interval · {intervalText(photo.interval)}</span>
            </div>)}
          </div>
          {order ? <a className="text-link" href="#inspection-order">View preliminary inspection order</a> :
            <h3>{recommendations[eligible ? result.priority : 'INSUFFICIENT']}</h3>}
          {!order && (eligible || result.priority === 'INSUFFICIENT') && <div className="priority-lines">
            {result.explanation.map((line, i) => <p key={i}>{line}</p>)}
          </div>}
          {stored && <p><strong>Reviewed assessment saved</strong> · {displayDate(stored.reviewed_at)}</p>}
        </>}
      </div>
      <p>Visual estimates cannot establish structural safety. Inspection order and maintenance decisions require human inspector approval.</p>
      {result && <details className="bv-details">
        <summary>Technical evidence and BVDI rules</summary>
        <p>Completion-Interval Severity Assessment · {result.version}</p>
        <p>{result.rules.join(' · ')}</p>
        {order && <p>Relative comparison · {order.version}. The lower end of one range must exceed the upper end of the other.
          Equal priority requires matching complete reviewed grades. Field protocols guide evidence collection and do not prescribe the order.</p>}
        <div className="comparison-grid">{photos.map((photo, i) => <div key={photo.inspection_id}>
          <strong>Bridge {sides[i]} · {labelText(photo.visibility)} visibility</strong>
          {photo.findings.map(item => {
            const finding = result.photos[i].findings.find(row => row.id === item.id)
            return <p key={item.id}>{description(item)} · {confirmed && item.confirmed
              ? 'Confirmed · ' + intervalText(finding?.interval)
              : 'Unconfirmed · Preview interval ' + intervalText(finding?.preview_interval)}</p>
          })}
          <p>Missing evidence · {result.photos[i].missing.join(', ') || 'None'}</p>
        </div>)}</div>
        <p>Model suggestions and retrieved references are available under Automated observations. Masks cannot measure depth, crack width or material loss.</p>
      </details>}
      {saveError && <ErrorNotice message={saveError} />}
      <div className="inline-actions bv-actions">
        <button className="btn btn-primary" disabled={saving || !!stored || !confirmed || !reviewed || !result}
          onClick={() => void save()}>{saving ? 'Saving…' : 'Save reviewed assessment'}</button>
        <Link className="btn btn-secondary" to="/inspections">Open inspection history</Link>
        <Link className="btn btn-secondary" to="/inspections/new">Start new inspection</Link>

      </div>
      <p>Saving keeps the automated reports unchanged. To reopen a saved review, compare the same inspections in the same order.</p>
    </section>
  </section>
}
