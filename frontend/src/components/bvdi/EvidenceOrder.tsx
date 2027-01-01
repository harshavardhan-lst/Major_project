import type { EvidenceCard, Preliminary, Photo } from '../../types/bvdi'
import { labelText, safeSourceUrl } from '../../utils/display'

export const titles = {
  A_FIRST: 'Bridge A first',
  B_FIRST: 'Bridge B first',
  EQUAL: 'Comparable priority',
  INSUFFICIENT: 'Insufficient evidence',
}

export function PhotoEstimate({ value }: { value: Preliminary }) {
  const photo = value.photo_check
  if (!photo) return null
  const heading = {
    A_FIRST: 'Review photo A first', B_FIRST: 'Review photo B first',
    EQUAL: 'Comparable visible change', INSUFFICIENT: 'No photo order supported',
  }
  return <section className="panel content-panel" aria-label="AI photo estimate">
    <div className="bv-row">
      <strong>AI photo estimate · Experimental</strong>
      <span className="bv-status">{photo.photos.map((p, i) =>
        'Photo ' + 'AB'[i] + ' · ' + (p?.grade ?? 'Unavailable')).join(' / ')}</span>
    </div>
    <h2>{heading[photo.outcome]}</h2>
    <ol>{photo.explanation.map(line => <li key={line}>{line}</li>)}</ol>
    <small>Visible area only. Separate from BVDI and engineer approval. FHWA guides field checks only.</small>
    {photo.photos.some(p => p?.cue) && <details className="bv-details">
      <summary>Photo evidence and field checks</summary>
      {photo.photos.map((p, i) => p?.cue && <div key={i}>
        <strong>Photo {'AB'[i]}</strong>
        <p>{p.cue}</p>
        {p.reference ? <p>{p.reference.check} · <a className="text-link"
          href={safeSourceUrl(p.reference.url) ?? undefined} target="_blank" rel="noreferrer">
          FHWA {p.reference.locator}</a></p> : <p>No matching field protocol retrieved.</p>}
      </div>)}
    </details>}
  </section>
}

export function EvidenceOrder({ value }: { value: Preliminary }) {
  const check = value.field_check
  return <section id="inspection-order" aria-label="Preliminary inspection order" className="panel content-panel bv-order">
    <div className="bv-row">
      <strong>{check ? 'Preliminary field check' : 'Preliminary inspection order'}</strong>
      <span className="bv-status">{value.basis === 'engineer' ? 'Reviewed observations' : 'Screened model findings'}</span>
    </div>
    <div role="status">
      <h2>{check ? 'Bridge ' + check.side + ' first for a steel check' : titles[value.outcome]}</h2>
      <ol className="priority-lines">{value.explanation.map((line, i) => <li key={i}>{line}</li>)}</ol>
    </div>
    {check && <div className="bv-note">
      <strong>Verify on site</strong> &middot; {check.action}
      <p><a className="text-link" href={safeSourceUrl(check.url ?? '') ?? undefined} target="_blank" rel="noreferrer">
        FHWA {check.protocol} &sect; {check.section}</a> describes the check. The suggested order is experimental.</p>
      <p>Overall priority &middot; {titles[value.outcome]}. {check.limitation}</p>
    </div>}
    <small>Provisional visual comparison · Engineer approval required · No structural safety rating</small>
  </section>
}

export function EvidenceLinks({ card }: { card: EvidenceCard }) {
  return <>
    <p>Qwen view · {labelText(card.view ?? 'unknown')}{card.range && ' · Comparison range ' + card.range.join(' to ')}</p>
    {card.rows.some(row => row.screened && row.candidate_zone) && <p>
      <strong>Candidate regions</strong> &middot; {card.rows.filter(row => row.screened && row.candidate_zone)
        .map(row => labelText(row.damage) + ' (' + row.candidate_zone + ')').join(', ')}
    </p>}
    {card.rows.filter(r => r.note && r.detector === 'no').map(row =>
      <p key={row.damage} className="bv-note">{labelText(row.damage)} &middot; Detector and visual description disagree.</p>)}
    {card.gap && <p className="bv-note">To assess the full view · {card.gap}</p>}
    <details className="bv-details bv-links">
      <summary>Evidence and field checks ({card.guidance.length} matched)</summary>
      {card.rows.map(row => {
        const refs = card.guidance.filter(ref => ref.damage === row.damage)
        return <section key={row.damage}>
          <strong>{labelText(row.damage)} · {row.screened ? 'Screened by software' : 'Unconfirmed'}</strong>
          <p>Qwen · {row.detector ?? 'unknown'} · SegFormer · {row.region ?? 'no retained region'}</p>
          {row.adapter_check && <p>Evidence adapter &middot; {row.adapter_check.status}
            {row.adapter_check.feature && <> &middot; {labelText(row.adapter_check.feature)} (candidate image zone: {row.adapter_check.zone})</>}
          </p>}
          {row.display_cue && <p>{row.display_cue}</p>}
          {row.reported_zone && <p>Model position cue &middot; {row.reported_zone}</p>}
          {row.candidate_zone && <p>Segmentation peak &middot; {row.candidate_zone} (image coordinates only)</p>}
          {row.note && <p>{row.note}</p>}
          {row.conflict && <p>Conflicting observations</p>}
          {row.screened && <>
            <p>Location · {row.location ?? 'unknown'} · Spread · {row.extent ?? 'unknown'} · Material effect · {row.effect ?? 'unknown'}</p>
            {row.attribute_evidence && <p>Attribute response · {row.attribute_evidence}</p>}
            {row.features.length > 0 && <p>Model cues · {row.features.map(labelText).join(', ')}</p>}
            {!refs.length && <p>No matching protocol for this component and finding.</p>}
          </>}
          {refs.map(ref => <div key={ref.locator}>
            <p>{ref.check}.</p>
            <a className="text-link" target="_blank" rel="noreferrer" href={safeSourceUrl(ref.url) ?? undefined}>
              {ref.title} · {ref.locator}
            </a>
            <p>{ref.excerpt}</p>
          </div>)}
        </section>
      })}
      <small>Matches use the suggested component. Verify material and applicability. Protocols guide documentation only. Masks and co-occurrence cannot prove dimensions or interaction.</small>
    </details>
  </>
}

export function prepareDraft(photo: Photo, card: EvidenceCard): Photo {
  const findings = photo.findings.map(f => {
    const row = card.rows.find(r => r.damage === f.damage && r.screened && !r.conflict)
    if (!row || f.presence !== 'unresolved' || f.contradictory || f.confirmed || f.extent || f.effect || f.location) return f
    const site = row.location?.trim() ?? ''
    const location = site.length <= 160 && !/^(unknown|uncertain|unavailable|none|n\/a|na|unresolved)[. -]*$/i.test(site) ? site : ''
    return { ...f, presence: 'present' as const, confirmed: false, location,
      extent: (['localized', 'distributed', 'widespread'].indexOf(row.extent ?? '') + 1 || null) as typeof f.extent,
      effect: (['superficial', 'pronounced'].indexOf(row.effect ?? '') + 1 || null) as typeof f.effect }
  })
  return { ...photo, findings }
}
