import { useRef, useState } from 'react'
import type { ComparisonFinding } from '../../types/api'
import { damageClasses, type Damage, type Diagnostics, type Finding, type Interval, type Photo, type PhotoResult } from '../../types/bvdi'
import { labelText } from '../../utils/display'

const guidance: Record<Damage, string> = {
  crack: 'Check for individual or distributed cracks and visible separation or displacement.',
  corrosion: 'Distinguish staining from metal oxidation. Look for surface deterioration.',
  spalling: 'Look for visible concrete loss, from surface chipping to pronounced detachment.',
  exposed_reinforcement: 'Check for visible bars and surface deterioration. Exposure alone cannot establish section loss.',
}
const extents = ['Cannot determine', 'Localized', 'Distributed', 'Widespread']
const effects = ['Cannot determine', 'Superficial', 'Pronounced']

const presenceQuestions: Record<Damage, string> = {
  crack: 'Is there a fracture in the surface, or could this be a joint?',
  corrosion: 'Is rust visible on the metal itself?',
  spalling: 'Is concrete missing at a broken edge or recess?',
  exposed_reinforcement: 'Do the bars emerge from the concrete?',
}

// Navigate to one existing control. This never supplies or confirms an answer.
function nextCheck({ visibility, findings }: Photo, result?: PhotoResult) {
  if (visibility !== 'adequate' || !findings.length || findings.every(f => f.confirmed)) return
  const conflict = findings.find(f => f.contradictory)
  if (conflict) return { id: conflict.id, field: 'conflict', question: 'Which observations disagree? Keep the conflict marked if unresolved.' }
  const pending = findings.find(f => f.presence === 'unresolved')
  if (pending) return { id: pending.id, field: 'presence', question: presenceQuestions[pending.damage] }
  for (const f of findings.filter(f => f.presence === 'present')) {
    const name = labelText(f.damage).toLowerCase()
    const row = result?.findings.find(r => r.id === f.id)
    if (!f.location.trim() || row?.missing?.includes('location'))
      return { id: f.id, field: 'location', question: `Where in the photo is the ${name}?` }
  }
  for (const f of findings.filter(f => f.presence === 'present')) {
    if (result && result.clarification !== undefined && result.clarification?.id !== f.id) continue
    const name = labelText(f.damage).toLowerCase()
    const row = result?.findings.find(r => r.id === f.id)
    if (!f.extent) return { id: f.id, field: 'extent', question: `How far does the ${name} spread across the visible surface?` }
    const range = row?.preview_interval
    if (!f.effect && range && range[0] !== range[1])
      return { id: f.id, field: 'effect', question: guidance[f.damage] }
  }
}

export const intervalText = (value?: Interval) => value ? '[' + value.join(', ') + ']' : 'Unavailable'

export function newFinding(side: string, damage: Damage): Finding {
  return { id: side + '_' + damage, damage, presence: 'unresolved', extent: null, effect: null,
    location: '', contradictory: false, confirmed: false }
}

export function description(finding: Finding) {
  const fields = [labelText(finding.damage), labelText(finding.presence)]
  if (finding.presence === 'present') fields.push(finding.location || 'Location unknown',
    extents[finding.extent ?? 0] + ' extent', effects[finding.effect ?? 0] + ' effect')
  if (finding.contradictory) fields.push('Conflicting evidence')
  return fields.join(' · ')
}

function Observation({ finding, update, result, confirmed, origin }: {
  finding: Finding; update: (finding: Finding) => void; result?: PhotoResult['findings'][number]
  confirmed: boolean; origin: string
}) {
  const [cleared, setCleared] = useState(false)
  const { presence, extent, effect, damage } = finding
  const conflict = presence === 'absent' && (extent !== null || effect !== null)
  const reviewed = confirmed && finding.confirmed
  return <fieldset className="bv-finding" data-finding={finding.id}>
    <legend>{labelText(damage)} <small>· {origin}</small></legend>
    <p>{guidance[damage]}</p>
    <div className="segmented" role="group" aria-label="Presence">
      {(['unresolved', 'present', 'absent'] as const).map(value =>
        <button key={value} type="button" data-check={presence === value ? 'presence' : undefined} aria-pressed={presence === value} onClick={() => {
          if (presence === value && !conflict) return
          setCleared(value === 'absent' && (extent !== null || effect !== null))
          update({ ...finding, presence: value, ...(value !== 'present' && { extent: null, effect: null, location: '' }) })
        }}>{labelText(value)}</button>)}
    </div>
    {conflict && <p role="alert">Conflict. An absent finding cannot have extent or effect. Select Absent again to clear them.</p>}
    {cleared && <p role="status">Extent and effect cleared. An absent finding with either value would be rejected as a conflict.</p>}
    {presence === 'present' && <>
      <label>Location in photo<input data-check="location" type="text" maxLength={160} placeholder="e.g. lower left edge" value={finding.location}
        onChange={event => update({ ...finding, location: event.target.value })} /></label>
      <div className="bv-fields">
        <label>Visible extent<select data-check="extent" value={extent ?? 0} onChange={event =>
          update({ ...finding, extent: (Number(event.target.value) || null) as Finding['extent'] })}>
          {extents.map((value, index) => <option key={value} value={index}>{value}</option>)}
        </select></label>
        <label>Material effect<select data-check="effect" value={effect ?? 0} onChange={event =>
          update({ ...finding, effect: (Number(event.target.value) || null) as Finding['effect'] })}>
          {effects.map((value, index) => <option key={value} value={index}>{value}</option>)}
        </select></label>
      </div>
      <strong aria-live="polite">{reviewed ? 'Confirmed interval' : 'Preview interval'} · {
        intervalText(reviewed ? result?.interval : result?.preview_interval)}</strong>
    </>}
    <label className="confirm-observations"><input data-check="conflict" type="checkbox" checked={finding.contradictory}
      onChange={event => update({ ...finding, contradictory: event.target.checked })} />Conflicting evidence</label>
  </fieldset>
}

export function Observations({ side, photo, info, report, result, confirmed, update }: {
  side: string; photo: Photo; info: Diagnostics; report: ComparisonFinding; result?: PhotoResult
  confirmed: boolean; update: (next: Photo) => void
}) {
  const { findings, visibility } = photo
  const panel = useRef<HTMLFieldSetElement>(null)
  const check = nextCheck(photo, result)
  const quality = info.view_quality ?? report.target_review?.view_quality
  const differs = quality && visibility !== 'unknown' && visibility !== (quality === 'clear' ? 'adequate' : quality)
  const remaining = damageClasses.filter(damage => !findings.some(item => item.damage === damage))
  const unresolved = Number(visibility !== 'adequate') + findings.reduce((count, finding) =>
    count + Number(finding.presence === 'unresolved') + Number(finding.contradictory) +
    (finding.presence === 'present' ? Number(!finding.location.trim()) + Number(!finding.extent) + Number(!finding.effect) : 0), 0)

  function revise(next: Photo) {
    update({ ...next, findings: next.findings.map(item => ({ ...item, confirmed: false })) })
  }

  return <fieldset ref={panel} className="bv-observations panel content-panel">
    <legend>Bridge {side} observations</legend>
    {visibility === 'unknown' && <p>Can you see enough surface detail to assess this photo?</p>}
    {(visibility === 'limited' || visibility === 'poor') && <p>Get a clearer view before ranking this bridge. Leave hidden details unknown.</p>}
    {check && <div className="bv-row"><p>{check.question}</p>
      <button type="button" className="btn btn-secondary" onClick={() => {
        const target = panel.current?.querySelector<HTMLElement>(`[data-finding="${check.id}"] [data-check="${check.field}"]`)
        const group = target?.closest('details')
        if (group) group.open = true
        target?.focus()
      }}>Go to check</button></div>}
    <div className="bv-row">
      <label>Visibility<select value={visibility} onChange={event => revise({ ...photo, visibility: event.target.value as Photo['visibility'] })}>
        {['unknown', 'adequate', 'limited', 'poor'].map(value => <option key={value} value={value}>{labelText(value)}</option>)}
      </select></label>
      <strong aria-live="polite">{unresolved} unresolved {unresolved === 1 ? 'observation' : 'observations'}</strong>
    </div>
    {quality && <p className={differs ? 'bv-note' : undefined}>Qwen visibility · {labelText(quality)}
      {differs && ' — Your assessment differs. Verify the view independently.'}</p>}
    {!findings.length && <p>No suggested findings. Check for missed damage. A lack of findings does not establish Low severity.</p>}
    {findings.map((finding, index) => {
      const editor = <Observation key={finding.id} finding={finding} confirmed={confirmed}
      result={result?.findings.find(row => row.id === finding.id)}
      origin={info.supported.includes(finding.damage) ? 'Qwen-supported' : info.suggested.includes(finding.damage) ? 'AI suggestion' : 'Reviewer added'}
      update={next => revise({ ...photo, findings: findings.map(item => item.id === next.id ? next : item) })} />
      if (findings.length === 1) return editor
      return <details className="bv-details" key={finding.id}
        open={check ? check.id === finding.id : index === 0 && visibility !== 'limited' && visibility !== 'poor'}>
        <summary>{description(finding)}</summary>
        {editor}
      </details>
    })}
    {remaining.length > 0 && <label>Add missed finding<select value="" onChange={event => {
      const damage = remaining.find(name => name === event.target.value)
      if (!damage) return
      const added = newFinding(side, damage)
      if (findings.some(item => item.id === added.id)) added.id = crypto.randomUUID()
      revise({ ...photo, findings: [...findings, added] })
    }}>
      <option value="">Choose a damage class</option>
      {remaining.map(name => <option key={name} value={name}>{labelText(name)}</option>)}
    </select></label>}
    {findings.length > 0 && <label className="confirm-observations bv-verify">
      <input type="checkbox" checked={findings.every(item => item.confirmed)}
        onChange={event => update({ ...photo, findings: findings.map(item => ({ ...item, confirmed: event.target.checked })) })} />
      I reviewed all Bridge {side} observations, including any unknowns.
    </label>}
  </fieldset>
}
