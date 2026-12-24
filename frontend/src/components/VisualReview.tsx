import { useState, type FormEvent } from 'react'
import { ErrorNotice, SeverityBadge } from '../components/ui'
import { api, errorText } from '../services/api'
import type { InspectionComparison } from '../types/api'
import { labelText } from '../utils/display'

const effects: Record<string, string[]> = {
  crack: ['hairline', 'displaced concrete'],
  corrosion: ['surface-only rust', 'deep pits in metal'],
  spalling: ['shallow chipping', 'large detached pieces'],
  exposed_reinforcement: ['deep pits in exposed bars'],
}

function choice(name: string, title: string, options: string[]) {
  return <label>{title}<select name={name} defaultValue="uncertain">
    <option value="uncertain">Uncertain</option>
    {options.map(value => <option key={value} value={value}>{labelText(value)}</option>)}
  </select></label>
}

export function priorityTitle(result: InspectionComparison) {
  if (result.status === 'suggested') return 'Prioritize Bridge ' + (result.higher_review_priority === result.inspections[0].inspection_id ? 1 : 2)
  return result.status === 'tie' ? 'Equal priority' : 'Insufficient evidence to determine priority'
}

export function VisualReview({ comparison }: { comparison: InspectionComparison }) {
  const [result, setResult] = useState<InspectionComparison>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const { inspections } = comparison
  const [remaining, setRemaining] = useState(() => inspections.map(item => item.damage_types.length * 3))
  if (!inspections.every(item => item.run_kind === 'model' && item.visible_evidence &&
    item.damage_types.length && item.damage_types.every(label => Object.hasOwn(effects, label)))) {
    return <p className="panel content-panel">Engineer-assisted grading requires two model reports with supported findings. Review the original photos if evidence is missing.</p>
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const payload = inspections.map(({ inspection_id, damage_types }, i) => ({
      inspection_id, confirmed: data.has('confirmed' + i),
      findings: Object.fromEntries(damage_types.map(label => [label,
        Object.fromEntries(['location', 'extent', 'effect'].map(field => [field, data.get(i + label + field)]))])),
    }))
    setBusy(true); setError(''); setResult(undefined)
    try { setResult(await api.reviewComparison(payload)) }
    catch (err) { setError(errorText(err)) }
    finally { setBusy(false) }
  }

  return <details className="panel content-panel assisted-review">
    <summary>Engineer-Assisted Assessment</summary>
    <p>Check each original photo independently. Leave unclear or unlisted effects uncertain. This review is temporary. Leaving the comparison clears your entries and keeps both automated reports unchanged.</p>
    <p><strong>Spread guide</strong> · Localized means one small area, distributed means separate areas, and widespread means much of the visible surface. Do not infer depth or size from the photo.</p>
    <form className="page-stack" onChange={event => {
      setResult(undefined)
      setError('')
      if (event.target instanceof HTMLSelectElement) {
        const group = event.target.closest('fieldset')
        if (!group) return
        const count = Array.from(group.querySelectorAll('select')).filter(el => el.value === 'uncertain').length
        setRemaining(values => values.map((v, i) => i === Number(group.dataset.side) ? count : v))
        const confirmation = group.querySelector<HTMLInputElement>('input[type=checkbox]')
        if (confirmation) confirmation.checked = false
      }
    }} onSubmit={submit}>
      <div className="comparison-grid">{inspections.map((item, i) =>
        <fieldset key={item.inspection_id} data-side={i} disabled={busy} className="page-stack panel content-panel">
          <legend>Bridge {i + 1} · Image {i ? 'B' : 'A'}</legend>
          <div className="review-context">
            <strong>Automated grade · {item.level}</strong>
            <div>{item.visual_rationale}</div>
            <div aria-live="polite">{remaining[i] ? `${remaining[i]} unresolved fields` : 'All fields entered. Confirm only after checking the photo.'}</div>
          </div>
          {item.damage_types.map(label => <div key={label} className="review-form">
            <strong>{labelText(label)}</strong>
            {choice(i + label + 'location', 'Position in view', ['upper', 'middle', 'lower', 'across the frame'])}
            {choice(i + label + 'extent', 'Spread on visible surface', ['localized', 'distributed', 'widespread'])}
            {choice(i + label + 'effect', 'Visible material effect', effects[label])}
          </div>)}
          <label className="confirm-observations"><input type="checkbox" disabled={remaining[i] > 0} name={'confirmed' + i} /> I verified the view is clear, confirmed every listed finding and resolved any other indications.</label>
        </fieldset>)}</div>
      <button className="btn btn-secondary" disabled={busy}>{busy ? 'Checking observations…' : 'Compare engineer observations'}</button>
      {error && <ErrorNotice message={error} />}
    </form>
    {result && <div role="status" aria-label="Engineer-assisted result" className="assisted-result">
      <h3>Engineer-assisted result · {priorityTitle(result)}</h3>
      <div className="comparison-grid">{result.inspections.map((item, i) =>
        <div className="screening-card" key={item.inspection_id}>
          <strong>Bridge {i + 1} · {item.level === 'Uncertain' ? 'Unresolved' : 'Reviewer-confirmed observations'}</strong>
          <div>Provisional grade <SeverityBadge level={item.level} /></div>
          <small>{item.visual_rationale}</small>
        </div>)}</div>
      <div className="priority-lines">{result.explanation?.map(line => <p key={line}>{line}</p>)}</div>
      <small>Grades use the provisional rubric and your confirmed observations. Professional review required.</small>
      <details><summary>Review inputs and references</summary>
        {result.inspections.map((item, i) => <div key={item.inspection_id}><strong>Bridge {i + 1}</strong>
          <p>{item.visible_evidence}</p>{item.citations.map(c => <p key={c.locator}>{c.title} · {c.locator} — {c.excerpt}</p>)}</div>)}
      </details>
    </div>}
  </details>
}
