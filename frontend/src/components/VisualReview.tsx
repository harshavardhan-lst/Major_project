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
  if (!inspections.every(item => item.run_kind === 'model' && item.visible_evidence &&
    item.damage_types.length && item.damage_types.every(label => Object.hasOwn(effects, label)))) return null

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
    <p>Check each original photo independently. Leave any unclear or unlisted effect uncertain. Your observations apply only to this comparison and never replace the saved automated results.</p>
    <form className="page-stack" onChange={event => {
      setResult(undefined)
      setError('')
      if (event.target instanceof HTMLSelectElement) {
        const confirmation = event.target.closest('fieldset')?.querySelector<HTMLInputElement>('input[type=checkbox]')
        if (confirmation) confirmation.checked = false
      }
    }} onSubmit={submit}>
      <div className="comparison-grid">{inspections.map((item, i) =>
        <fieldset key={item.inspection_id} disabled={busy} className="page-stack panel content-panel">
          <legend>Bridge {i + 1} · Image {i ? 'B' : 'A'}</legend>
          {item.damage_types.map(label => <div key={label} className="review-form">
            <strong>{labelText(label)}</strong>
            {choice(i + label + 'location', 'Position in view', ['upper', 'middle', 'lower', 'across the frame'])}
            {choice(i + label + 'extent', 'Spread on visible surface', ['localized', 'distributed', 'widespread'])}
            {choice(i + label + 'effect', 'Visible material effect', effects[label])}
          </div>)}
          <label className="confirm-observations"><input type="checkbox" name={'confirmed' + i} /> I verified the view is clear, confirmed every listed finding and resolved any other indications.</label>
        </fieldset>)}</div>
      <button className="btn btn-secondary" disabled={busy}>{busy ? 'Checking observations…' : 'Compare engineer observations'}</button>
      {error && <ErrorNotice message={error} />}
    </form>
    {result && <div role="status" aria-label="Engineer-assisted result" className="assisted-result">
      <h3>Engineer-assisted result · {priorityTitle(result)}</h3>
      {result.inspections.map((item, i) => <div key={item.inspection_id}>Bridge {i + 1} <SeverityBadge level={item.level} /></div>)}
      <div className="priority-lines">{result.explanation?.map(line => <p key={line}>{line}</p>)}</div>
      <small>Based on the observations you entered and the provisional rubric. Professional review required.</small>
      <details><summary>Review inputs and references</summary>
        {result.inspections.map((item, i) => <div key={item.inspection_id}><strong>Bridge {i + 1}</strong>
          <p>{item.visible_evidence}</p>{item.citations.map(c => <p key={c.locator}>{c.title} · {c.locator} — {c.excerpt}</p>)}</div>)}
      </details>
    </div>}
  </details>
}
