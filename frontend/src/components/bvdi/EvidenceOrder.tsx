import type { EvidenceCard, Preliminary, Photo } from '../../types/bvdi'
import { labelText, safeSourceUrl } from '../../utils/display'

export const titles = {
  A_FIRST: 'Bridge A first',
  B_FIRST: 'Bridge B first',
  EQUAL: 'Comparable priority',
  INSUFFICIENT: 'Insufficient evidence',
}

export function EvidenceOrder({ value }: { value: Preliminary }) {
  return <section id="inspection-order" aria-label="Preliminary inspection order" className="panel content-panel bv-order">
    <div className="bv-row">
      <strong>Preliminary inspection order</strong>
      <span className="bv-status">{value.basis === 'engineer' ? 'Reviewed observations' : 'Screened model findings'}</span>
    </div>
    <div role="status">
      <h2>{titles[value.outcome]}</h2>
      <ol className="priority-lines">{value.explanation.map((line, i) => <li key={i}>{line}</li>)}</ol>
    </div>
    <small>Provisional visual comparison · Engineer approval required · No structural safety rating</small>
  </section>
}

export function EvidenceLinks({ card }: { card: EvidenceCard }) {
  return <>
    <p>Qwen view · {labelText(card.view ?? 'unknown')}{card.range && ' · Comparison range ' + card.range.join(' to ')}</p>
    {card.rows.filter(row => row.screened && row.cue).map(row =>
      <p key={row.damage}><strong>{labelText(row.damage)}</strong> &middot; {row.cue}
        {row.conflict && ' (conflicting evidence)'}</p>)}
    {card.gap && <p className="bv-note">Needed for comparison · {card.gap}</p>}
    <details className="bv-details bv-links">
      <summary>Evidence and field checks ({card.guidance.length} matched)</summary>
      {card.rows.map(row => {
        const refs = card.guidance.filter(ref => ref.damage === row.damage)
        return <section key={row.damage}>
          <strong>{labelText(row.damage)} · {row.screened ? 'Screened by software' : 'Unconfirmed'}</strong>
          <p>Qwen · {row.detector ?? 'unknown'} · SegFormer · {row.region ?? 'no retained region'}</p>
          {!row.screened && row.cue && <p>{row.cue}</p>}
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
