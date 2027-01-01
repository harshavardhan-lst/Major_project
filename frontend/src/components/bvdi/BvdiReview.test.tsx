import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Outlet, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { ComparisonResult } from '../../pages/CompareInspections'
import { api, ApiError } from '../../services/api'
import type { ComparisonFinding, InspectionComparison } from '../../types/api'
import type { BvdiInputs, BvdiResult, Diagnostics, Finding, Pair, PhotoResult } from '../../types/bvdi'

// Entirely synthetic model-shaped responses. No inspection storage, images or inference.
const ids: Pair<string> = ['10000000-0000-4000-8000-000000000001', '20000000-0000-4000-8000-000000000002']
const report: ComparisonFinding = {
  inspection_id: ids[0], run_kind: 'model', image_filename: 'fixture-a.png', damage_types: ['crack'],
  level: 'Uncertain', visual_rationale: 'Synthetic rationale', visual_extent: 'Uncertain',
  bridge_component: null, damage_location: null, visible_evidence: 'Synthetic observation',
  uncertainty_reason: null, limitations: [], reference_status: 'available',
  target_review: { predictions: { crack: 'yes' }, view_quality: 'limited' },
  citations: [{ title: 'Synthetic guideline', source: 'Fixture', locator: 'A', excerpt: 'Test context', source_url: null }],
}
const comparison: InspectionComparison = {
  inspections: [report, { ...report, inspection_id: ids[1], image_filename: 'fixture-b.png', damage_types: ['spalling'], citations: [] }],
  reason: 'Synthetic automated summary', status: 'review_required', higher_review_priority: null, human_inspector_review_required: true,
}
const layer = {
  mask: 'data:image/png;base64,AA==', pixels: 20, fraction: 0.2, supported: true,
  components: 2, largest_share: 0.6, dispersion: 0.25,
}
const first: Diagnostics = {
  suggested: ['crack'], supported: ['crack'], component: null, location: 'Model location', status: 'available',
  diagnostic: {
    width: 10, height: 10, classes: { crack: layer, corrosion: { ...layer, supported: false } },
    union_pixels: 20, frame_fraction: 0.2, shared_pixels: 0, triple_pixels: 0, component_coverage: null,
  },
}
const second: Diagnostics = {
  suggested: [], supported: ['spalling'], component: null, location: null, status: 'unavailable', diagnostic: null,
}
const reviewedFinding: Finding = { id: 'A_crack', damage: 'crack', presence: 'present', extent: 3, effect: 2,
  location: 'Top', contradictory: false, confirmed: true }
const savedInputs: BvdiInputs = {
  photos: [
    { inspection_id: ids[0], visibility: 'adequate', findings: [reviewedFinding] },
    { inspection_id: ids[1], visibility: 'adequate', findings: [
      { ...reviewedFinding, id: 'B_spalling', damage: 'spalling', extent: 1, effect: 1, location: 'Edge' },
    ] },
  ], confirmed: true, comparable: true, save: true,
}
const unknown: PhotoResult = { grade: 'Uncertain', interval: null, missing: ['reviewer confirmation'], findings: [] }
const draft: BvdiResult = {
  version: 'synthetic-rubric', priority: 'INSUFFICIENT', saved: false, reviewed_at: null, rules: ['Synthetic evidence gate'],
  photos: [{ ...unknown, findings: [{ id: 'A_crack', damage: 'crack', preview_interval: ['Moderate', 'Moderate'], interval: null }] }, unknown],
  explanation: ['A needs confirmation.', 'B needs confirmation.', 'No inspection order is available.'],
}
const decision: BvdiResult = {
  ...draft, priority: 'A_FIRST', explanation: ['A shows cracking.', 'B shows concrete loss.', 'A has a higher provisional grade.'],
  photos: [
    { grade: 'High', interval: ['High', 'High'], missing: [], findings: [
      { id: 'A_crack', damage: 'crack', interval: ['High', 'High'], preview_interval: ['High', 'High'] },
    ] },
    { grade: 'Low', interval: ['Low', 'Low'], missing: [], findings: [
      { id: 'B_spalling', damage: 'spalling', interval: ['Low', 'Low'], preview_interval: ['Low', 'Low'] },
    ] },
  ],
}
const saved = { ...decision, inputs: savedInputs, saved: true, reviewed_at: '2026-12-01T12:00:00Z' }
const unavailable = new ApiError('Not available', 'review_unavailable', 404)

beforeEach(() => {
  vi.spyOn(api, 'compare').mockResolvedValue(comparison)
  vi.spyOn(api, 'savedBvdi').mockResolvedValue(null)
  vi.spyOn(api, 'diagnostics').mockImplementation(async id => id === ids[0] ? first : second)
  vi.spyOn(api, 'bvdi').mockResolvedValue(draft)
})
afterEach(() => { cleanup(); vi.restoreAllMocks() })

function open() {
  return render(<MemoryRouter><Routes><Route element={<Outlet context={{}} />}>
    <Route index element={<ComparisonResult pair={ids} />} />
  </Route></Routes></MemoryRouter>)
}

const form = (side: string) => within(screen.getByRole('group', { name: 'Bridge ' + side + ' observations' }))
const change = (control: HTMLElement, value: string) => fireEvent.change(control, { target: { value } })
const lastBody = () => vi.mocked(api.bvdi).mock.calls.at(-1)![0]

it('renders conditional protocol context and damage tags in both screening and print', async () => {
  const ref = { title: 'Concrete protocol', locator: 'FLD-DC-VIC-005', excerpt: 'Document the location.',
    url: 'https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/049.cfm',
    damage_types: ['crack'], reference_scope: 'General topic reference', scope_note: 'Concrete elements only' }
  const item = { count: 1, score: 25, screening_level: 'Low', supported: ['crack'], additional_candidates: [] }
  vi.mocked(api.compare).mockResolvedValue({ ...comparison, visual_screening: {
    method: 'visual_category_count_v1', scope: 'Educational photo-screening index.',
    A: { ...item, references: [ref] }, B: { ...item, references: [] },
    priority: 'EQUAL', explanation: ['First photo.', 'Second photo.', 'Same count.'],
  } })
  open()
  const panel = await screen.findByRole('region', { name: 'Photo screening' })
  for (const container of [panel, document.querySelector<HTMLElement>('.bv-print')!]) {
    const view = within(container)
    for (const text of [ref.title, ref.locator + ' · Crack', ref.excerpt, ref.reference_scope, ref.scope_note,
      'No applicable source retrieved.']) expect(view.getByText(text)).toBeTruthy()
    expect(view.getByText(ref.url).getAttribute('href')).toBe(ref.url)
  }
})

it('shows screening without starting a review and keeps the formal assessment accessible', async () => {
  const item = { count: 1, score: 25, screening_level: 'Low', supported: ['crack'],
    additional_candidates: ['corrosion'], references: [] }
  vi.mocked(api.compare).mockResolvedValue({ ...comparison, visual_screening: {
    method: 'visual_category_count_v1', scope: 'Educational photo-screening index.',
    A: item, B: { ...item, supported: ['spalling'], additional_candidates: [] },
    priority: 'EQUAL', explanation: ['First photo.', 'Second photo.', 'Same count.'],
  } })
  open()
  const panel = within(await screen.findByRole('region', { name: 'Photo screening' }))
  expect(panel.getByText('Equal screening scores')).toBeTruthy()
  expect(panel.getAllByText('Low · 25/100')).toHaveLength(2)
  expect(panel.getAllByRole('listitem')).toHaveLength(3)
  expect(panel.getByText(/Unconfirmed.*Corrosion/)).toBeTruthy()
  expect(panel.getAllByText('No applicable source retrieved.')).toHaveLength(2)
  expect(screen.queryByText('Save reviewed assessment')).toBeNull()
  expect(api.bvdi).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Open engineering assessment' }))
  await screen.findByText('Save reviewed assessment')
  await waitFor(() => expect(api.bvdi).toHaveBeenCalled())
  expect(lastBody().save).toBe(false)
  expect(lastBody().confirmed).toBe(false)
})

it('shows one three-line order and copies only screened fields into an unconfirmed draft', async () => {
  const empty = { component: null, view: 'limited', range: null, unresolved: [], guidance: [], gap: 'a clearer view', rows: [] }
  vi.mocked(api.bvdi).mockResolvedValue({ ...draft, preliminary: {
    version: 'fixture', basis: 'screened_model', outcome: 'INSUFFICIENT', explanation: ['A photo.', 'B photo.', 'Check the view.'],
    cards: [{ ...empty, rows: [{
      damage: 'crack', screened: true, detector: 'yes', region: null, cue: 'Fixture', conflict: false,
      note: null, location: 'upper left', extent: null, effect: null, features: [], attribute_evidence: null,
    }] }, empty],
  } })
  open()
  await screen.findByText('Check the view.')
  expect(document.querySelectorAll('.priority-lines li')).toHaveLength(3)
  expect(document.querySelectorAll('.priority-lines')).toHaveLength(1)
  // The preliminary order replaces the old conclusion, but must retain its sources.
  fireEvent.click(screen.getByText('Automated observations and engineering references'))
  fireEvent.click(screen.getByText('Technical evidence and engineering references'))
  expect(screen.getByText('Synthetic guideline')).toBeTruthy()
  expect(screen.queryByText('Synthetic automated summary')).toBeNull()
  expect(screen.getByText(/AI-generated draft/)).toBeTruthy()
  expect(form('A').getByLabelText<HTMLInputElement>('Location in photo').value).toBe('upper left')
  expect(lastBody().photos[0].findings[0].presence).toBe('unresolved')
  expect(api.bvdi).toHaveBeenCalledTimes(1)
  change(form('A').getByLabelText('Visibility'), 'adequate')
  await waitFor(() => expect(lastBody().photos[0].findings[0].presence).toBe('present'))
  expect(lastBody().photos[0].findings[0]).toMatchObject({ location: 'upper left', extent: null, effect: null, confirmed: false })
  expect(lastBody().photos[1].findings[0].presence).toBe('unresolved')
  expect(lastBody().confirmed).toBe(false)
  expect(lastBody().save).toBe(false)
})

it('does not reapply a discarded draft or convert a conflicting cue into an answer', async () => {
  const row = {
    damage: 'crack' as const, screened: true, detector: 'yes', region: null, cue: 'Fixture', conflict: false,
    note: null, location: 'unknown', extent: 'localized', effect: null, features: [], attribute_evidence: null,
  }
  const card = { component: null, view: 'clear', range: null, unresolved: [], guidance: [], gap: null, rows: [row] }
  vi.mocked(api.bvdi).mockResolvedValue({ ...draft, preliminary: {
    version: 'fixture', basis: 'screened_model', outcome: 'INSUFFICIENT', explanation: ['First.', 'Second.', 'Check.'],
    cards: [card, { ...card, rows: [{ ...row, damage: 'spalling', conflict: true }] }],
  } })
  open()
  await screen.findByText('Check.')
  const a = form('A')
  expect(a.getByLabelText<HTMLInputElement>('Location in photo').value).toBe('')
  expect(a.getByLabelText<HTMLSelectElement>('Visible extent').value).toBe('1')
  expect(form('B').getByText('Unresolved').getAttribute('aria-pressed')).toBe('true')
  fireEvent.click(a.getByText('Unresolved'))
  await waitFor(() => expect(api.bvdi).toHaveBeenCalledTimes(2))
  await screen.findByText('Check.')
  expect(a.getByText('Unresolved').getAttribute('aria-pressed')).toBe('true')
  expect(lastBody().photos[0].findings[0]).toMatchObject({ presence: 'unresolved', extent: null, confirmed: false })
})

it('points to one outstanding check without choosing or confirming an observation', async () => {
  open()
  await screen.findByText('Insufficient evidence — Engineer review required')
  const a = form('A')
  change(a.getByLabelText('Visibility'), 'limited')
  expect(a.getByText(/Get a clearer view/)).toBeTruthy()
  expect(a.queryByText('Go to check')).toBeNull()
  change(a.getByLabelText('Visibility'), 'adequate')
  fireEvent.click(a.getByText('Go to check'))
  expect(document.activeElement).toBe(a.getByText('Unresolved'))
  fireEvent.click(a.getByText('Present'))
  fireEvent.click(a.getByText('Go to check'))
  expect(document.activeElement).toBe(a.getByLabelText('Location in photo'))
  change(a.getByLabelText('Location in photo'), 'upper edge')
  fireEvent.click(a.getByText('Go to check'))
  expect(document.activeElement).toBe(a.getByLabelText('Visible extent'))
  change(a.getByLabelText('Visible extent'), '2')
  await waitFor(() => expect(lastBody().photos[0].findings[0].extent).toBe(2))
  expect(a.queryByText('Go to check')).toBeNull()
  expect(lastBody().photos[0].findings[0]).toMatchObject({ effect: null, confirmed: false })
  expect(lastBody().confirmed).toBe(false)
})

it('starts with unique unresolved suggestions, independent visibility and no implied confirmation', async () => {
  vi.mocked(api.diagnostics).mockResolvedValueOnce({ ...first, suggested: ['crack', 'corrosion', 'crack'] })
  open()
  await screen.findByText('Insufficient evidence — Engineer review required')
  expect(api.savedBvdi).toHaveBeenCalledWith(...ids, expect.any(AbortSignal))
  expect(lastBody()).toMatchObject({ confirmed: false, comparable: false, save: false })
  expect(lastBody().photos[0].findings.map(row => row.damage)).toEqual(['crack', 'corrosion'])
  expect(lastBody().photos[1].findings.map(row => row.damage)).toEqual(['spalling'])
  for (const photo of lastBody().photos) {
    expect(photo.visibility).toBe('unknown')
    for (const row of photo.findings) {
      expect(row.id).toMatch(/^[A-Za-z0-9_-]{1,64}$/)
      expect(row).toMatchObject({ confirmed: false, presence: 'unresolved', location: '', extent: null, effect: null })
    }
  }
  expect(screen.queryByLabelText(/Visible extent/)).toBeNull()
  expect((screen.getByText('Save reviewed assessment') as HTMLButtonElement).disabled).toBe(true)
  fireEvent.click(screen.getByText('Automated observations and engineering references'))
  expect(screen.getByText('Synthetic automated summary')).toBeTruthy()
  fireEvent.click(screen.getByText('Technical evidence and engineering references'))
  expect(screen.getByText('Synthetic guideline')).toBeTruthy()
})

it('shows supported layers over the authenticated photo, keeps raw layers opt-in and tolerates missing masks', async () => {
  open()
  const card = within(await screen.findByRole('article', { name: 'Bridge A' }))
  expect(card.getByAltText('Bridge A saved photograph').getAttribute('src')).toBe('/api/inspections/' + ids[0] + '/preview')
  expect(card.getByAltText('Crack candidate mask').getAttribute('src')).toBe(layer.mask)
  expect(card.queryByAltText('Corrosion candidate mask')).toBeNull()
  fireEvent.click(card.getByLabelText('Corrosion · Raw only'))
  expect(card.getByAltText('Corrosion candidate mask')).toBeTruthy()
  change(card.getByLabelText('Overlay opacity'), '30')
  change(card.getByLabelText('Zoom'), '200')
  expect(card.getByAltText('Crack candidate mask').parentElement?.style.opacity).toBe('0.3')
  fireEvent.click(card.getByText('Original'))
  expect(card.queryAllByAltText(/candidate mask/)).toHaveLength(0)
  fireEvent.click(card.getByText('Reset view'))
  expect(card.getAllByAltText(/candidate mask/)).toHaveLength(1)
  expect((card.getByLabelText('Zoom') as HTMLInputElement).value).toBe('100')
  fireEvent.click(card.getByText(/Diagnostic measurements · 20.000%/))
  expect(card.getByText('Component coverage').nextElementSibling?.textContent).toBe('Unavailable')
  expect(screen.getByText(/Segmentation unavailable/)).toBeTruthy()
  expect(form('B').getByText('Present')).toBeTruthy()
})

it('previews a point interval without grading, flags disagreement, clears absent details and adds missed classes', async () => {
  open()
  await screen.findByText('Bridge A observations')
  const a = form('A')
  change(a.getByLabelText(/^Visibility/), 'adequate')
  expect(a.getByText(/Your assessment differs/)).toBeTruthy()
  fireEvent.click(a.getByText('Present'))
  change(a.getByLabelText(/^Visible extent/), '2')
  await a.findByText('Preview interval · [Moderate, Moderate]')
  expect(lastBody().photos[0].findings[0]).toMatchObject({ presence: 'present', confirmed: false, extent: 2, effect: null })
  expect(screen.getByText('Insufficient evidence — Engineer review required')).toBeTruthy()
  fireEvent.click(a.getByText('Absent'))
  expect(a.getByText(/rejected as a conflict/)).toBeTruthy()
  change(a.getByLabelText(/^Add missed finding/), 'exposed_reinforcement')
  await waitFor(() => expect(lastBody().photos[0].findings).toHaveLength(2))
  expect(lastBody().photos[0].findings[0]).toMatchObject({ presence: 'absent', extent: null, effect: null })
  expect(lastBody().photos[0].findings[1]).toMatchObject({ damage: 'exposed_reinforcement', presence: 'unresolved', confirmed: false })
})

it('requires explicit photo and assessment review, previews before saving and invalidates edited results', async () => {
  vi.mocked(api.bvdi).mockImplementation(async inputs => inputs.save ? saved : inputs.confirmed && inputs.comparable ? decision : draft)
  open()
  await screen.findByText('Bridge A observations')
  const confirm = screen.getByLabelText(/I confirm this assessment/) as HTMLInputElement
  expect(confirm.disabled).toBe(true)
  for (const side of ['A', 'B']) {
    const group = form(side)
    change(group.getByLabelText(/^Visibility/), 'adequate')
    fireEvent.click(group.getByText('Present'))
    change(group.getByLabelText('Location in photo'), side === 'A' ? 'Top' : 'Edge')
    change(group.getByLabelText(/^Visible extent/), side === 'A' ? '3' : '1')
    change(group.getByLabelText(/^Material effect/), side === 'A' ? '2' : '1')
    fireEvent.click(group.getByLabelText(/I reviewed all/))
  }
  fireEvent.click(screen.getByLabelText(/These views are comparable/))
  fireEvent.click(confirm)
  await screen.findByText('Bridge A — Earlier inspection recommended')
  expect(lastBody()).toEqual({ ...savedInputs, save: false })
  expect(screen.getByText('Confirmed interval · [High, High]')).toBeTruthy()
  expect(screen.getByRole('status', { name: 'Comparative recommendation' }).querySelectorAll('.priority-lines p')).toHaveLength(3)
  fireEvent.click(screen.getByText('Save reviewed assessment'))
  await screen.findByText('Reviewed assessment saved')
  expect(lastBody()).toEqual(savedInputs)
  fireEvent.click(form('A').getByLabelText('Conflicting evidence'))
  expect(screen.queryByText('Bridge A — Earlier inspection recommended')).toBeNull()
  expect(confirm.checked).toBe(false)
  expect((form('A').getByLabelText(/I reviewed all/) as HTMLInputElement).checked).toBe(false)
  expect((form('B').getByLabelText(/I reviewed all/) as HTMLInputElement).checked).toBe(true)
  await screen.findByText('Insufficient evidence — Engineer review required')
  expect(lastBody().photos[0].findings[0]).toMatchObject({ contradictory: true, confirmed: false })
  expect(api.diagnostics).toHaveBeenCalledTimes(2)
})

const savedPriorities: [BvdiResult['priority'], string][] = [
  ['A_FIRST', 'Bridge A — Earlier inspection recommended'],
  ['B_FIRST', 'Bridge B — Earlier inspection recommended'],
  ['EQUAL', 'Equivalent visual inspection priority'],
]

it.each(savedPriorities)('restores the ordered %s result without sending a mutation', async (priority, label) => {
  vi.mocked(api.savedBvdi).mockResolvedValue({ ...saved, priority })
  open()
  await screen.findByText(label)
  expect((form('A').getByLabelText('Location in photo') as HTMLInputElement).value).toBe('Top')
  expect(api.bvdi).not.toHaveBeenCalled()
  fireEvent.click(screen.getByLabelText(/These views are comparable/))
  expect(screen.queryByText(label)).toBeNull()
  expect((screen.getByLabelText(/I confirm this assessment/) as HTMLInputElement).checked).toBe(false)
})

it('ignores a late response from an earlier edit', async () => {
  let finish!: (value: BvdiResult) => void
  vi.mocked(api.bvdi).mockImplementationOnce(() => new Promise<BvdiResult>(resolve => { finish = resolve }))
  open()
  await waitFor(() => expect(api.bvdi).toHaveBeenCalledOnce())
  const signal = vi.mocked(api.bvdi).mock.calls[0][1]
  fireEvent.click(form('A').getByText('Present'))
  expect(signal?.aborted).toBe(true)
  await screen.findByText('Preview interval · [Moderate, Moderate]')
  await act(async () => finish({ ...draft, photos: [unknown, unknown] }))
  expect(screen.getByText('Preview interval · [Moderate, Moderate]')).toBeTruthy()
})

it('falls back only when both diagnostic routes are unavailable', async () => {
  vi.mocked(api.diagnostics).mockRejectedValue(unavailable)
  vi.mocked(api.savedBvdi).mockRejectedValue(unavailable)
  open()
  expect(await screen.findByText('Engineer-Assisted Assessment')).toBeTruthy()
  expect(api.bvdi).not.toHaveBeenCalled()
})

it('keeps the assisted form when one diagnostic request fails', async () => {
  vi.mocked(api.diagnostics).mockRejectedValueOnce(unavailable)
  open()
  await screen.findByText('Bridge A observations')
  expect(screen.getByText(/Diagnostics could not be loaded/)).toBeTruthy()
  expect(screen.queryByText('Engineer-Assisted Assessment')).toBeNull()
})

it('prevents a saved assessment from being applied to reversed IDs', async () => {
  vi.mocked(api.savedBvdi).mockResolvedValue({ ...saved, inputs: {
    ...savedInputs, photos: [savedInputs.photos[1], savedInputs.photos[0]],
  } })
  open()
  expect(await screen.findByText(/does not match the selected inspection order/)).toBeTruthy()
  expect(api.bvdi).not.toHaveBeenCalled()
})
