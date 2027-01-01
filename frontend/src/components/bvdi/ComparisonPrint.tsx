import { useEffect, useState } from 'react'
import { createPortal, flushSync } from 'react-dom'
import type { BvdiInputs, BvdiResult, Diagnostics, Pair, Preliminary } from '../../types/bvdi'
import { labelText, safeSourceUrl } from '../../utils/display'
import { description, intervalText } from './Observations'
import { titles } from './EvidenceOrder'

// Print the complete decision independently of zoom, layer toggles and collapsed panels.
// Only the authenticated preview and default corroborated layers are included.
export function ComparisonPrint({ order, result, inputs, diagnostics }: {
  order: Preliminary; result: BvdiResult; inputs: BvdiInputs; diagnostics: Pair<Diagnostics>
}) {
  const [printing, setPrinting] = useState(false)
  useEffect(() => {
    const start = () => flushSync(() => setPrinting(true))
    const end = () => setPrinting(false)
    window.addEventListener('beforeprint', start)
    window.addEventListener('afterprint', end)
    return () => {
      window.removeEventListener('beforeprint', start)
      window.removeEventListener('afterprint', end)
    }
  }, [])
  if (!printing) return null

  return createPortal(<article className="bv-print">
    <header>BRIDGEINSPECT AI &nbsp; / &nbsp; PHOTO COMPARISON</header>
    <h1>{order.field_check ? 'Bridge ' + order.field_check.side + ' first for a steel check'
      : 'Preliminary order  - ' + titles[order.outcome]}</h1>
    <p>{order.basis === 'engineer' ? 'Engineer-reviewed observations' : 'Automated screening only'} &middot; {result.version}</p>
    <ol>{order.explanation.map((line, i) => <li key={i}>{line}</li>)}</ol>
    {order.photo_check && <>
      <strong>Experimental AI photo estimate · Separate from BVDI and engineer approval</strong>
      <ol>{order.photo_check.explanation.map(line => <li key={line}>{line}</li>)}</ol>
    </>}
    {order.field_check && <p><strong>Experimental field check only.</strong> {order.field_check.action}
      {' '}{order.field_check.protocol} &sect; {order.field_check.section} covers the check, not the ranking.
      {' '}Overall priority &middot; {titles[order.outcome]}. {order.field_check.limitation}</p>}
    <p><strong>Provisional. Engineer approval required.</strong> The comparison describes visible conditions only.
      It does not establish structural safety or authorize maintenance.</p>
    {order.cards.map((card, i) => {
      const photo = inputs.photos[i]
      const assessment = result.photos[i]
      const src = '/api/inspections/' + encodeURIComponent(photo.inspection_id) + '/preview'
      const data = diagnostics[i].diagnostic
      const masks = Object.entries(data?.classes ?? {}).filter(([, m]) =>
        m.supported && m.pixels > 0 && m.mask?.startsWith('data:image/png;base64,'))
      return <section key={photo.inspection_id}>
        <h2>Bridge {'AB'[i]} &middot; {assessment.grade}</h2>
        <small>Inspection {photo.inspection_id}</small>
        <div className="bv-plates">
          <div><img src={src} alt="Saved photograph" />Saved photograph</div>
          <div>{masks.length ? <>
            <div className="bv-overlay"><img src={src} alt="" />
              {masks.map(([name, mask]) => <img key={name} alt={name} src={mask.mask} />)}
            </div>Candidate overlay &middot; {masks.map(([name]) => labelText(name)).join(', ')}
          </> : data ? 'No corroborated mask to display' : 'Candidate regions unavailable'}</div>
        </div>
        <p>Screened &middot; {diagnostics[i].supported.map(labelText).join(', ') || 'No supported finding'}<br />
          BVDI interval &middot; {intervalText(assessment.interval)} &nbsp; Comparison range &middot; {intervalText(card.range)}</p>
        {card.gap && <p><strong>Needed</strong> &middot; {card.gap}</p>}
      </section>
    })}
    {order.cards.map((card, i) => <section className="bv-sheet" key={i}>
      <header>BRIDGEINSPECT AI &nbsp; / &nbsp; EVIDENCE RECORD</header>
      <h1>Bridge {'AB'[i]} &middot; {card.component || 'Component unknown'}</h1>
      <p>Model view quality &middot; {card.view || 'Unknown'} &nbsp; / &nbsp; Provisional, engineer review required</p>
      <h2>Automated screening</h2>
      {!card.rows.length && <p>No supported finding. Damage cannot be ruled out.</p>}
      {card.rows.map(row => <div className="bv-item" key={row.damage}>
        <strong>{labelText(row.damage)} &middot; {row.conflict ? 'Conflicting' : row.screened ? 'Screened' : 'Unconfirmed'}</strong>
        <p>Detector &middot; {row.detector || 'unknown'} &nbsp; / &nbsp; Region &middot; {row.region || 'none retained'}</p>
        {row.display_cue && <p>{row.display_cue}</p>}
        {row.candidate_zone && <p>Candidate mask peak &middot; {row.candidate_zone} in the photo</p>}
        {row.reported_zone && <p>Model position cue &middot; {row.reported_zone}</p>}
        {row.note && <p>{row.note}</p>}
        {row.screened && <p>Location &middot; {row.location || 'unknown'} &nbsp; Spread &middot; {row.extent || 'unknown'}
          &nbsp; Effect &middot; {row.effect || 'unknown'}</p>}
      </div>)}
      <p>Candidate pixels cannot establish physical area, depth or material loss.</p>
      {inputs.confirmed && <><h2>Engineer review &middot; {result.saved ? 'Saved' : 'Unsaved'}</h2>
        {inputs.photos[i].findings.filter(f => f.confirmed).map(f => <p key={f.id}>{description(f)}</p>)}</>}
      <h2>Field guidance</h2>
      {!card.guidance.length && <p>No matching protocol for this component and screened evidence.</p>}
      {card.guidance.map(ref => <div className="bv-item" key={ref.damage + ref.locator}>
        <strong>{labelText(ref.damage)} &middot; {ref.check}</strong>
        <p>{ref.excerpt}</p>
        <a href={safeSourceUrl(ref.url) ?? undefined}>{ref.title} &middot; {ref.locator}</a>
      </div>)}
      <p>Verify component and material on site. Field protocols guide documentation and do not set inspection order.</p>
    </section>)}
  </article>, document.body)
}
