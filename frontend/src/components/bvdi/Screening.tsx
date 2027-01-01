import { createPortal } from 'react-dom'
import type { InspectionComparison, PhotoScreen, VisualScreening } from '../../types/api'
import type { Diagnostics, Pair } from '../../types/bvdi'
import { labelText, safeSourceUrl } from '../../utils/display'
import { DiagnosticViewer } from './DiagnosticViewer'

const sides = ['A', 'B'] as const

function Conclusion({ value }: { value: VisualScreening }) {
  return <>
    <strong>Photo screening priority</strong>
    <h2>{value.priority === 'EQUAL' ? 'Equal screening scores' : 'Photo ' + value.priority[0] + ' first'}</h2>
    <ol>{value.explanation.map(line => <li key={line}>{line}</li>)}</ol>
    <small>{value.scope} Each supported category adds 25 points. Inspection decisions require engineer approval.</small>
  </>
}

function Findings({ item }: { item: PhotoScreen }) {
  return <>
    <p>Visual screening level · <strong>{item.screening_level} · {item.score}/100</strong></p>
    <p>Detected damage · {item.supported.map(labelText).join(', ') || 'None supported'}</p>
    {!!item.additional_candidates.length && <p>Unconfirmed · {item.additional_candidates.map(labelText).join(', ')} (excluded)</p>}
  </>
}

function Sources({ item }: { item: PhotoScreen }) {
  if (!item.references.length) return <p>No applicable source retrieved.</p>
  return <>
    <small>FHWA describes field procedures only. The scoring and order are project-defined.</small>
    {item.references.map(ref => <div className="bv-item" key={ref.url + ref.locator}>
      <strong>{ref.locator} · {ref.damage_types.map(labelText).join(', ')}</strong>
      <p>{ref.title || 'FHWA'}</p>
      {ref.reference_scope && <strong>{ref.reference_scope}</strong>}
      {ref.scope_note && <p>{ref.scope_note}</p>}
      <p>{ref.excerpt}</p>
      <a className="text-link" href={safeSourceUrl(ref.url) ?? undefined} target="_blank" rel="noreferrer">{ref.url}</a>
    </div>)}
  </>
}

export function Screening({ value, reports, diagnostics }: {
  value: VisualScreening; reports: InspectionComparison['inspections']; diagnostics: Pair<Diagnostics>
}) {
  function download() {
    const data = { visual_screening: value, inspections: reports, requires_engineer_approval: true }
    const href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    const a = document.createElement('a')
    a.href = href
    a.download = 'BridgeInspect_screening.json'
    a.click()
    setTimeout(() => URL.revokeObjectURL(href), 1000)
  }
  return <section aria-label="Photo screening" className="page-stack bv-review">
    <div className="panel content-panel">
      <Conclusion value={value} />
      <div className="inline-actions bv-actions">
        <button className="btn btn-primary" onClick={() => window.print()}>Print / Save PDF</button>
        <button className="btn btn-secondary" onClick={download}>Download comparison JSON</button>
      </div>
    </div>
    <div className="comparison-grid">{sides.map((side, i) =>
      <article className="panel content-panel bv-photo" key={side}>
        <h3>Photo {side}{value.priority === side + '_FIRST' && ' · Selected'}</h3>
        <Findings item={value[side]} />
        <DiagnosticViewer id={reports[i].inspection_id} side={side} info={diagnostics[i]} />
        {value[side].references.length ? <details className="bv-details" open>
          <summary>FHWA references ({value[side].references.length})</summary>
          <Sources item={value[side]} />
        </details> : <p>No applicable source retrieved.</p>}
      </article>)}</div>
    {createPortal(<article className="bv-print">
      <header>BRIDGEINSPECT AI / PROVISIONAL PHOTO SCREENING</header>
      <Conclusion value={value} />
      {sides.map((side, i) => {
        const src = '/api/inspections/' + encodeURIComponent(reports[i].inspection_id) + '/preview'
        const layers = Object.values(diagnostics[i].diagnostic?.classes ?? {}).filter(
          m => m.supported && m.pixels > 0 && m.mask?.startsWith('data:image/png;base64,'))
        return <section key={side}>
          <h2>Photo {side}</h2>
          <Findings item={value[side]} />
          <small>{reports[i].inspection_id}</small>
          <div className="bv-plates">
            <div><img src={src} alt="Original photograph" />Original</div>
            {layers.length ? <div><div className="bv-overlay"><img src={src} alt="" />
              {layers.map((m, index) => <img key={index} src={m.mask ?? ''} alt="" />)}
            </div>Candidate overlay</div> : 'No supported overlay available'}
          </div>
        </section>
      })}
      {sides.map(side => <section key={side}><h2>Photo {side} · FHWA references</h2>
        <Sources item={value[side]} /></section>)}
    </article>, document.body)}
  </section>
}
