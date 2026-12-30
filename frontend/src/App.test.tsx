import { labelText } from './utils/display'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { ApiError, api, sessionExpired } from './services/api'
import type { ComparisonFinding, Inspection, InspectionSummary, KnowledgeStatus, SessionInfo, SystemInfo } from './types/api'
import * as upload from './utils/imageUpload'

vi.mock('./components/DistributionChart', () => ({
  default: ({ data }: { data: { name: string; count: number }[] }) => <div role="img" aria-label={data.map((item) => `${item.name}: ${item.count}`).join(', ')} />,
}))

const fixtureId = '10000000-0000-4000-8000-000000000001'
const otherId = '20000000-0000-4000-8000-000000000002'
const time = '2026-12-09T09:30:00Z'
const session: SessionInfo = {
  user: { user_id: 'owner-fixture', email: 'engineer@example.test', full_name: 'Engineer Fixture', role: 'engineer',
    status: 'active', created_at: 0, updated_at: 0, last_login_at: null },
  csrf_token: 'test-csrf', expires_at: Math.floor(Date.now() / 1000) + 3600,
}
const knowledge: KnowledgeStatus = {
  status: 'ready', explanation: 'Synthetic test index metadata.', embedding_model: 'synthetic/index@fixture',
  index_state: 'ready', embedding_state: 'ready',
  source_count: 7, record_count: 7, categories: ['guideline'], embedding_dimensions: 384,
}
const row: InspectionSummary = {
  inspection_id: fixtureId, inspected_at_utc: time, inference_mode: 'synthetic', review_status: 'pending',
  image_filename: 'synthetic_concrete_panel.png', run_kind: 'synthetic', visual_severity: 'Uncertain', damage_types: ['uncertain'],
}
const fixture: Inspection = {
  report: {
    schema_version: 2, inspection_id: fixtureId, inspected_at_utc: time, run_kind: 'synthetic',
    inference_mode: 'synthetic', inference_provenance: 'synthetic_fixture',
    image: { filename: 'synthetic_concrete_panel.png', oriented_dimensions: [640, 360], processed_dimensions: [640, 360], color_mode: 'RGB' },
    model: { name: 'synthetic/scripted-fixture', revision: 'demo-v1' },
    vision: {
      observation: { bridge_component: null, damage_types: ['uncertain'], damage_location: null, visible_evidence: null,
        uncertainty_reason: 'Synthetic fixture is indeterminate.', raw_model_response: 'fixture', response_status: 'fallback' },
      attempts: [{ prompt_variant: 'test', raw_response: 'fixture', status: 'fallback', validation_reason: 'Synthetic test fallback.' }],
    },
    visual_severity: { level: 'Uncertain', justification: 'Synthetic evidence is insufficient.', rules_fired: ['uncertain_observation'],
      rubric_version: 'provisional_visual_v1', supporting_visible_evidence: null },
    limitations: ['Synthetic fixture only.'], inspection_concerns: ['Confirm visibility.'],
    suggested_inspection_follow_up: 'Seek a clearer view.', reference_status: 'no_matches',
    retrieved_engineering_references: [],
    reasoning: { status: 'insufficient_evidence', explanation: 'No verified section matched the fixture.', links: [], cautions: [] },
    human_inspector_review_required: true,
  },
  review: { status: 'pending', notes: '', updated_at_utc: null },
}

function open(route: string) { return render(<MemoryRouter initialEntries={[route]}><App /></MemoryRouter>) }
const systemInfo: SystemInfo = {
  synthetic: true, model: fixture.report.model, knowledge, inference_mode: 'synthetic',
  inference_status: 'ready', upload_limits: upload.defaultUploadLimits, inspection_timeout_seconds: 120,
  readiness: { status: 'ready', database: 'ready', knowledge: 'ready', inference: 'ready', accepts_inspections: true },
}
const warming: SystemInfo = {
  ...systemInfo,
  knowledge: { ...knowledge, status: 'initializing', embedding_state: 'initializing',
    explanation: 'The engineering knowledge service is preparing for inspections.' },
  readiness: { ...systemInfo.readiness, knowledge: 'initializing', status: 'initializing', accepts_inspections: false },
}
function history(records: InspectionSummary[]) {
  vi.spyOn(api, 'page').mockImplementation(async (limit, offset, _signal, filters) => {
    const items = records.filter((item) => (!filters?.search || item.damage_types.includes(filters.search))
      && (!filters?.review_status || filters.review_status === item.review_status))
    return { items: items.slice(offset, offset + limit), total: items.length, limit, offset }
  })
  vi.spyOn(api, 'statistics').mockImplementation(async (scope) => {
    const rows = records.filter((item) => scope === 'all' || item.run_kind === scope)
    return {
      total: rows.length, reviewed: rows.filter((item) => item.review_status === 'reviewed').length,
      by_run_kind: { synthetic: rows.filter((item) => item.run_kind === 'synthetic').length,
        model: rows.filter((item) => item.run_kind === 'model').length },
      by_severity: {}, by_damage: {}, recent: rows.slice(0, 5),
    }
  })
}

beforeEach(() => {
  vi.spyOn(api, 'me').mockResolvedValue(session)
  vi.spyOn(api, 'health').mockResolvedValue({ status: 'ok' })
  vi.spyOn(api, 'system').mockResolvedValue(systemInfo)
  vi.spyOn(api, 'knowledge').mockResolvedValue(knowledge)
  vi.spyOn(api, 'inspection').mockResolvedValue(fixture)
  history([])
})
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

describe('inspection workspace', () => {
  it.each([390, 1280])('mounts the engineer routes at %i px', async width => {
    vi.stubGlobal('innerWidth', width)
    history([row])
    for (const path of ['/', '/inspections/new', '/inspections', '/inspections/' + fixtureId, '/compare', '/account', '/knowledge', '/about']) {
      const view = open(path)
      await waitFor(() => expect(view.container.querySelector('main h1')).toBeTruthy())
      view.unmount()
    }
  }, 15000)

  it('keeps trained damage checks visible when visual evidence and severity are uncertain', async () => {
    vi.spyOn(api, 'inspection').mockResolvedValue({
      ...fixture, report: { ...fixture.report, run_kind: 'model', inference_mode: 'remote_finetuned',
        target_review: { predictions: { crack: 'yes', corrosion: 'no', spalling: 'uncertain', exposed_reinforcement: 'no' },
          view_quality: 'limited' } },
    })
    open(`/inspections/${fixtureId}`)
    expect(await screen.findByText('Trained damage checks')).toBeTruthy()
    expect(screen.getByText(/Crack Yes.*Spalling Uncertain/)).toBeTruthy()
    expect(screen.getByText('Screened damage findings')).toBeTruthy()
    expect(screen.getByText('Limited')).toBeTruthy()
    expect(screen.getByText(/may lack supporting evidence/)).toBeTruthy()
  })

  it('shows a trained adapter mismatch and disables new analysis', async () => {
    vi.spyOn(api, 'system').mockResolvedValue({
      ...systemInfo, synthetic: false, inference_mode: 'remote_finetuned', inference_status: 'failed',
      readiness: { ...systemInfo.readiness, status: 'failed', inference: 'failed', accepts_inspections: false },
      remote_gpu: { connectivity: 'connected', model: 'failed', busy: false, code: 'adapter_mismatch' },
    })
    open('/inspections/new')
    expect(await screen.findByText(/did not identify the required trained adapter/)).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Analyze bridge' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.queryByText('Synthetic demonstration mode')).toBeNull()
  })

  it('shows insufficient physical memory and rechecks without discarding selections', async () => {
    const local = { ...systemInfo, synthetic: false, inference_mode: 'local_cpu_validation' as const }
    vi.mocked(api.system).mockResolvedValueOnce({ ...local, local_memory: {
      available_bytes: 2 * 2 ** 30, required_bytes: 3.25 * 2 ** 30, can_start: false,
    } }).mockResolvedValue({ ...local, local_memory: {
      available_bytes: 4 * 2 ** 30, required_bytes: 3.25 * 2 ** 30, can_start: true,
    } })
    vi.spyOn(upload, 'inspectFile').mockResolvedValue([640, 360])
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:pair', revokeObjectURL: vi.fn() }))
    let key = 0
    vi.stubGlobal('crypto', { randomUUID: () => String(++key), subtle: { digest: (_: string, data: ArrayBuffer) => data } })
    const photo = (value: number) => Object.assign(new File(['test'], 'photo.jpg'), {
      arrayBuffer: async () => new Uint8Array([value]).buffer,
    })
    open('/inspections/new')
    await screen.findByText(/Free more RAM before analyzing/)
    fireEvent.change(screen.getByLabelText('Choose image A'), { target: { files: [photo(1)] } })
    fireEvent.change(screen.getByLabelText('Choose image B'), { target: { files: [photo(2)] } })
    await screen.findByAltText('Preview of image A')
    await screen.findByAltText('Preview of image B')
    const submit = screen.getByRole('button', { name: 'Analyze both images' }) as HTMLButtonElement
    expect(submit.disabled).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Recheck RAM' }))
    await waitFor(() => expect(submit.disabled).toBe(false))
    expect(screen.getByAltText('Preview of image A')).toBeTruthy()
    expect(screen.getByAltText('Preview of image B')).toBeTruthy()
  })

  it('keeps completed local uploads and retries only the unfinished request with its original key', async () => {
    vi.mocked(api.system).mockResolvedValue({ ...systemInfo, synthetic: false, inference_mode: 'local_cpu_validation' })
    vi.spyOn(upload, 'inspectFile').mockResolvedValue([640, 360])
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:pair', revokeObjectURL: vi.fn() }))
    const photo = (value: number) => Object.assign(new File(['test'], 'photo.jpg'), {
      arrayBuffer: async () => new Uint8Array([value]).buffer,
    })
    let key = 0
    vi.stubGlobal('crypto', { randomUUID: () => String(++key), subtle: { digest: (_: string, data: ArrayBuffer) => data } })
    const saved = (id: string): Inspection => ({
      ...fixture, report: { ...fixture.report, inspection_id: id, inference_mode: 'local_cpu_validation', run_kind: 'model' },
    })
    const create = vi.spyOn(api, 'create').mockImplementationOnce(async () => {
      vi.mocked(api.system).mockResolvedValueOnce({
        ...systemInfo, synthetic: false, inference_mode: 'local_cpu_validation',
        local_memory: { available_bytes: 4 * 2 ** 30, commit_available_bytes: 2 * 2 ** 30,
          required_bytes: 3.25 * 2 ** 30, can_start: false },
      })
      return saved(fixtureId)
    })
      .mockRejectedValueOnce(new ApiError('Memory guard stopped B', 'inference_unavailable', 503))
      .mockResolvedValueOnce(saved(otherId))
    const compare = vi.spyOn(api, 'compare').mockRejectedValue(new Error('Comparison unavailable'))
    open('/inspections/new')
    const first = await screen.findByLabelText('Choose image A')
    const second = screen.getByLabelText('Choose image B')
    fireEvent.drop(first.closest('label')!, { dataTransfer: { files: [photo(1)] } })
    fireEvent.change(second, { target: { files: [photo(1)] } })
    await screen.findByText('Choose two different photographs.')
    const submit = screen.getByRole('button', { name: 'Analyze both images' }) as HTMLButtonElement
    expect(submit.disabled).toBe(true)
    fireEvent.change(second, { target: { files: [photo(2)] } })
    await waitFor(() => expect(submit.disabled).toBe(false))
    fireEvent.click(submit)
    await screen.findByText(/Windows commit headroom is too low/)
    expect(create).toHaveBeenCalledTimes(1)
    expect(submit.disabled).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Recheck RAM' }))
    await waitFor(() => expect(submit.disabled).toBe(false))
    fireEvent.click(submit)
    await screen.findByText('Memory guard stopped B')
    expect(screen.getByText(/Image A saved .* Automated screening/).textContent)
      .toContain(labelText(fixture.report.vision.observation.damage_types[0]))
    expect(sessionStorage.getItem('inspection-pending-' + session.user.user_id)).toBeNull()
    expect(screen.queryByText(/server may still be processing/)).toBeNull()
    expect(compare).not.toHaveBeenCalled()
    expect(screen.getByText('1 of 2 inspections saved.')).toBeTruthy()
    vi.mocked(api.system).mockRejectedValueOnce(new Error('Status refresh failed'))
    fireEvent.click(screen.getByTitle('Refresh service status'))
    await screen.findByText('Status refresh failed')
    expect((screen.getByRole('button', { name: 'Retry unfinished image' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByTitle('Refresh service status'))
    await screen.findByText('Backend online')
    expect(screen.queryByText('1 of 2 inspections saved.')).toBeTruthy()
    expect(screen.queryAllByAltText(/Preview of image/)).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: 'Retry unfinished image' }))
    await screen.findByText('Comparison unavailable')
    expect(compare).toHaveBeenCalledWith(fixtureId, otherId, expect.any(AbortSignal))
    const keys = create.mock.calls.map(call => call[2])
    expect(keys[0]).not.toBe(keys[1])
    expect(keys).toEqual([keys[0], keys[1], keys[1]])
  })

  it('compares distinct saved reports and discloses synthetic findings', async () => {
    history([row, { ...row, inspection_id: otherId, image_filename: 'second.png' }])
    const finding: ComparisonFinding = {
      inspection_id: fixtureId, image_filename: row.image_filename, run_kind: 'synthetic', level: 'Low',
      visual_rationale: 'Example rule.', damage_types: ['spalling'], bridge_component: null, damage_location: null,
      visual_extent: 'Localized', visible_evidence: 'Example concrete loss.', uncertainty_reason: null,
      limitations: ['Fixture only.'], reference_status: 'synthetic', citations: [],
    }
    const compare = vi.spyOn(api, 'compare').mockResolvedValue({
      status: 'review_required', higher_review_priority: null, inspections: [finding, { ...finding, inspection_id: otherId }],
      reason: 'A synthetic demonstration report is selected.', human_inspector_review_required: true,
      explanation: ['Bridge 1 has only a demonstration report.', 'Bridge 2 has only a demonstration report.',
        'Two real inspections are required to compare priority.'],
    })
    open('/compare')
    await waitFor(() => expect(screen.getAllByRole('option', { name: /second\.png/ })).toHaveLength(2))
    const a = screen.getByRole('combobox', { name: 'Inspection A' })
    const b = screen.getByRole('combobox', { name: 'Inspection B' })
    const button = screen.getByRole('button', { name: 'Compare' }) as HTMLButtonElement
    expect(button.disabled).toBe(true)
    fireEvent.change(a, { target: { value: fixtureId } })
    expect((within(b).getByRole('option', { name: /10000000/ }) as HTMLOptionElement).disabled).toBe(true)
    fireEvent.change(b, { target: { value: otherId } })
    fireEvent.click(button)
    await screen.findByRole('heading', { name: 'Insufficient evidence to determine priority' })
    expect(compare).toHaveBeenCalledWith(fixtureId, otherId, expect.any(AbortSignal))
    expect(screen.getByText('Synthetic demonstration comparison')).toBeTruthy()
    expect(screen.getByText('Human engineer review required.')).toBeTruthy()
    expect(screen.getByText('Two real inspections are required to compare priority.')).toBeTruthy()
    fireEvent.click(screen.getByText('Technical evidence and engineering references'))
    expect(screen.getAllByText('Example concrete loss.')).toHaveLength(2)
  })

  it('keeps protected reports unmounted for signed-out users', async () => {
    vi.spyOn(api, 'me').mockRejectedValue(new ApiError('Sign in to continue.', 'session_required', 401))
    open(`/inspections/${fixtureId}`)
    expect(await screen.findByRole('heading', { name: 'Sign in' })).toBeTruthy()
    expect(api.inspection).not.toHaveBeenCalled()
  })

  it('clears the active report when the API reports session expiration', async () => {
    open(`/inspections/${fixtureId}`)
    await screen.findByRole('heading', { name: 'Inspection report' })
    act(() => { window.dispatchEvent(new Event(sessionExpired)) })
    expect(await screen.findByText('Your session ended. Sign in to continue.')).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Inspection report' })).toBeNull()
    expect(api.inspection).toHaveBeenCalledTimes(1)
  })

  it('unmounts private records on logout and loads a newly signed-in workspace', async () => {
    history([row])
    const logout = vi.spyOn(api, 'logout').mockResolvedValue(undefined)
    const login = vi.spyOn(api, 'login').mockResolvedValue({ ...session,
      user: { ...session.user, user_id: 'different-fixture', full_name: 'Other Fixture' } })
    open('/inspections')
    await screen.findByRole('row', { name: /10000000/ })
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }))
    await screen.findByRole('heading', { name: 'Sign in' })
    expect(screen.queryByRole('row', { name: /10000000/ })).toBeNull()
    expect(logout).toHaveBeenCalledTimes(1)
    history([])
    fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'other@example.test' } })
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'test-passphrase-fixture' } })
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('heading', { name: 'Inspection dashboard' })).toBeTruthy()
    expect(login).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('row', { name: /10000000/ })).toBeNull()
  })

  it('shows administrator navigation and avoids inspection requests for administrators', async () => {
    vi.spyOn(api, 'me').mockResolvedValue({ ...session, user: { ...session.user, role: 'administrator' } })
    vi.spyOn(api, 'users').mockResolvedValue([])
    open('/inspections')
    expect(await screen.findByRole('heading', { name: 'Administration' })).toBeTruthy()
    expect(screen.queryByRole('link', { name: 'New inspection' })).toBeNull()
    expect(api.page).not.toHaveBeenCalled()
  })

  it('uses server dashboard metrics and scopes provenance without loading history pages', async () => {
    history([row, { ...row, inspection_id: otherId, run_kind: 'model', inference_mode: 'hosted_cuda',
      review_status: 'reviewed', damage_types: ['spalling'], visual_severity: 'Low' }])
    open('/')
    await screen.findByText('1 synthetic · 1 model')
    expect(screen.getByRole('heading', { name: 'Inspection dashboard' })).toBeTruthy()
    expect(screen.getByText('Backend online')).toBeTruthy()
    expect(screen.getByRole('row', { name: /10000000/ })).toBeTruthy()
    const filter = screen.getByRole('button', { name: /^Model$/ })
    fireEvent.click(filter)
    expect(screen.queryByRole('row', { name: /10000000/ })).toBeNull()
    expect(await screen.findByRole('row', { name: /20000000/ })).toBeTruthy()
    expect(api.page).not.toHaveBeenCalled()
  })

  it('shows the actual synthetic-mode warning and avoids charts without records', async () => {
    open('/')
    expect(await screen.findByText('Synthetic demonstration mode')).toBeTruthy()
    expect(screen.getByText(/Findings come from a generated fixture/)).toBeTruthy()
    expect(await screen.findByText('No distribution available')).toBeTruthy()
    expect(screen.queryByRole('img', { name: /Low: / })).toBeNull()
  })

  it('shows an empty inspection history', async () => {
    open('/inspections')
    expect(await screen.findByText('No inspections yet')).toBeTruthy()
    expect(screen.queryByRole('table')).toBeNull()
  })

  it('supports history search and review filters on saved labels', async () => {
    history([row, { ...row, inspection_id: otherId, review_status: 'reviewed', damage_types: ['spalling'] }])
    open('/inspections')
    await screen.findByRole('row', { name: /20000000/ })
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'spalling' } })
    expect(await screen.findByRole('row', { name: /20000000/ })).toBeTruthy()
    expect(screen.queryByRole('row', { name: /10000000/ })).toBeNull()
    fireEvent.change(screen.getByLabelText('Filter by review status'), { target: { value: 'pending' } })
    expect(await screen.findByText('No matching inspections')).toBeTruthy()
    expect(api.page).toHaveBeenLastCalledWith(20, 0, expect.any(AbortSignal), expect.objectContaining({
      search: 'spalling', review_status: 'pending',
    }))
  })

  it('requests only one bounded page at a time', async () => {
    const records = Array.from({ length: 21 }, (_, index) => ({
      ...row, inspection_id: `30000000-0000-4000-8000-${String(index).padStart(12, '0')}`,
      image_filename: `fixture-${index}.png`,
    }))
    history(records)
    open('/inspections')
    expect(await screen.findByText('1–20 of 21')).toBeTruthy()
    expect(api.page).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('21–21 of 21')).toBeTruthy()
    expect(api.page).toHaveBeenCalledTimes(2)
    expect(api.page).toHaveBeenLastCalledWith(20, 20, expect.any(AbortSignal), expect.any(Object))
    expect(screen.getByRole('button', { name: 'Next page' })).toHaveProperty('disabled', true)
  })

  it('disables inspection during warm-up and accepts it in disclosed degraded mode', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
    vi.spyOn(api, 'system').mockResolvedValueOnce(warming).mockResolvedValue({
      ...systemInfo,
      knowledge: { ...knowledge, status: 'failed', embedding_state: 'failed', explanation: 'MiniLM initialization failed.' },
      readiness: { ...systemInfo.readiness, status: 'degraded', knowledge: 'failed' },
    })
    vi.spyOn(upload, 'inspectFile').mockResolvedValue([640, 360])
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:fixture', revokeObjectURL: vi.fn() }))
    open('/inspections/new')
    await act(async () => {})
    expect(screen.getByText('The engineering knowledge service is preparing for inspections.')).toBeTruthy()
    const file = new File(['synthetic'], 'warmup.png', { type: 'image/png' })
    fireEvent.change(screen.getByLabelText('Select bridge image'), { target: { files: [file] } })
    await act(async () => {})
    expect(screen.getByRole('button', { name: /Analyze bridge/i })).toHaveProperty('disabled', true)
    await act(async () => { await vi.advanceTimersByTimeAsync(2_000) })
    expect(screen.getByText('Engineering references unavailable')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Analyze bridge/i })).toHaveProperty('disabled', false)
  })

  it('ends automatic readiness checks and allows a manual refresh', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
    const system = vi.spyOn(api, 'system').mockResolvedValue(warming)
    const view = open('/knowledge')
    await act(async () => {})
    await act(async () => { await vi.advanceTimersByTimeAsync(96_000) })
    expect(screen.getByText(/Automatic status checks have ended/)).toBeTruthy()
    const calls = system.mock.calls.length
    await act(async () => { await vi.advanceTimersByTimeAsync(30_000) })
    expect(system).toHaveBeenCalledTimes(calls)
    fireEvent.click(screen.getByTitle('Refresh service status'))
    await act(async () => {})
    expect(system).toHaveBeenCalledTimes(calls + 1)
    view.unmount()
    await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
    expect(system).toHaveBeenCalledTimes(calls + 1)
  })

  it('shows upload validation errors before making a request', async () => {
    const create = vi.spyOn(api, 'create')
    open('/inspections/new')
    await screen.findByText('Synthetic findings')
    fireEvent.change(screen.getByLabelText('Select bridge image'), { target: { files: [new File(['test'], 'synthetic.gif', { type: 'image/gif' })] } })
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Choose a JPG, JPEG, or PNG image.')
    expect(screen.getByRole('button', { name: /Analyze bridge/i })).toHaveProperty('disabled', true)
    expect(create).not.toHaveBeenCalled()
  })

  it('submits a validated image once and navigates to its saved report', async () => {
    vi.spyOn(upload, 'inspectFile').mockResolvedValue([640, 360])
    let complete!: (inspection: Inspection) => void
    const create = vi.spyOn(api, 'create').mockImplementation(() => new Promise((resolve) => { complete = resolve }))
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:fixture', revokeObjectURL: vi.fn() }))
    open('/inspections/new')
    await screen.findByText('Synthetic findings')
    const file = new File(['synthetic'], 'synthetic-upload.png', { type: 'image/png' })
    fireEvent.change(screen.getByLabelText('Select bridge image'), { target: { files: [file] } })
    await screen.findByText(file.name)
    fireEvent.click(screen.getByRole('button', { name: /Analyze bridge/i }))
    fireEvent.click(screen.getByRole('button', { name: /Analyzing image/i }))
    expect(create).toHaveBeenCalledExactlyOnceWith(file, expect.any(AbortSignal), expect.any(String), 120)
    complete(fixture)
    expect(await screen.findByRole('heading', { name: 'Inspection report' })).toBeTruthy()
    expect(screen.getByRole('img', { name: 'Uploaded bridge image' }).getAttribute('src')).toBe('blob:fixture')
  })

  it('checks history on return without uploading again or guessing the saved report', async () => {
    const marker = 'inspection-pending-' + session.user.user_id
    const create = vi.spyOn(api, 'create')
    sessionStorage.setItem(marker, 'interrupted')
    try {
      history([row])
      open('/inspections/new')
      expect(await screen.findByRole('heading', { name: /Check recent reports/ })).toBeTruthy()
      expect((await screen.findByRole('link', { name: /10000000/ })).getAttribute('href')).toBe('/inspections/' + fixtureId)
      expect(create).not.toHaveBeenCalled()
    } finally {
      sessionStorage.removeItem(marker)
    }
  })

  it.each(['{"report":', '{}', '{"report":{"inspection_id":"bad"}}'])('recovers through history after an unreadable success body %s', async body => {
    const marker = 'inspection-pending-' + session.user.user_id
    vi.spyOn(upload, 'inspectFile').mockResolvedValue([640, 360])
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:fixture', revokeObjectURL: vi.fn() }))
    const send = vi.fn().mockImplementation(async () => new Response(body, { status: 201 }))
    vi.stubGlobal('fetch', send)
    try {
      open('/inspections/new')
      const file = new File(['synthetic'], 'interrupted.png', { type: 'image/png' })
      fireEvent.change(await screen.findByLabelText('Select bridge image'), { target: { files: [file] } })
      await screen.findByText(file.name)
      fireEvent.click(screen.getByRole('button', { name: /Analyze bridge/i }))
      const error = await screen.findByRole('alert')
      expect(error.textContent).toContain('unexpected response')
      expect(sessionStorage.getItem(marker)).toBeTruthy()
      expect(screen.getByRole('heading', { name: /Check recent reports/ })).toBeTruthy()
      expect(send).toHaveBeenCalledTimes(1)
    } finally {
      sessionStorage.removeItem(marker)
    }
  })

  it('cancels the browser wait and retries the same selection with its original key', async () => {
    vi.spyOn(upload, 'inspectFile').mockResolvedValue([640, 360])
    const create = vi.spyOn(api, 'create').mockImplementationOnce((_file, signal) => new Promise((_resolve, reject) => {
      signal?.addEventListener('abort', () => reject(new DOMException('cancelled', 'AbortError')), { once: true })
    })).mockResolvedValueOnce(fixture)
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:fixture', revokeObjectURL: vi.fn() }))
    open('/inspections/new')
    await screen.findByText('Synthetic findings')
    const file = new File(['synthetic'], 'cancellable.png', { type: 'image/png' })
    fireEvent.change(screen.getByLabelText('Select bridge image'), { target: { files: [file] } })
    await screen.findByText(file.name)
    fireEvent.click(screen.getByRole('button', { name: /Analyze bridge/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel wait' }))
    expect(create.mock.calls[0][1]?.aborted).toBe(true)
    expect(await screen.findByText(/backend may still save/)).toBeTruthy()
    fireEvent.click(await screen.findByRole('button', { name: /Analyze bridge/i }))
    expect(await screen.findByRole('heading', { name: 'Inspection report' })).toBeTruthy()
    expect(create.mock.calls[1][2]).toBe(create.mock.calls[0][2])
  })

  it('shows an uncertain report, absent references, and absent historical photo', async () => {
    open(`/inspections/${fixtureId}`)
    expect(await screen.findByText('Synthetic inspection result')).toBeTruthy()
    expect(screen.getByText('Image preview unavailable')).toBeTruthy()
    expect(screen.getByText('No retrieved references')).toBeTruthy()
    const section = screen.getByRole('heading', { name: 'Inspection summary' }).closest('section')!
    expect(within(section).getAllByText('Uncertain')).toHaveLength(2)
    const rubric = screen.getByText('Severity assessment and applied rubric').closest('details')!
    expect(rubric.open).toBe(false)
    fireEvent.click(rubric.querySelector('summary')!)
    expect(rubric.open).toBe(true)
    expect(within(rubric).getByText('uncertain_observation')).toBeTruthy()
    expect(screen.getByText(/Validation fell back/)).toBeTruthy()
  })

  it('shows private GPU recovery and prevents a new upload from invoking inference', async () => {
    vi.spyOn(api, 'system').mockResolvedValue({
      ...systemInfo, synthetic: false, inference_mode: 'remote_gpu', inference_status: 'unavailable',
      readiness: { ...systemInfo.readiness, status: 'unavailable', inference: 'unavailable', accepts_inspections: false },
      remote_gpu: { connectivity: 'connected', model: 'unavailable', code: 'awaiting_previous_generation', busy: true },
    })
    const create = vi.spyOn(api, 'create')
    open('/inspections/new')
    expect(await screen.findByText(/Waiting for the GPU to finish/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Analyze bridge' })).toHaveProperty('disabled', true)
    expect(screen.queryByText('Synthetic findings')).toBeNull()
    expect(create).not.toHaveBeenCalled()
  })

  it('saves review notes separately from the observation', async () => {
    const save = vi.spyOn(api, 'updateReview').mockResolvedValue({ status: 'reviewed', notes: 'Synthetic review.', updated_at_utc: time })
    open(`/inspections/${fixtureId}`)
    await screen.findByRole('heading', { name: 'Engineer review' })
    fireEvent.change(screen.getByLabelText('Review status'), { target: { value: 'reviewed' } })
    fireEvent.change(screen.getByLabelText('Review notes'), { target: { value: 'Synthetic review.' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save review' }))
    expect(await screen.findByText('Engineer review saved.')).toBeTruthy()
    expect(save).toHaveBeenCalledWith(fixtureId, { status: 'reviewed', notes: 'Synthetic review.' })
    const summary = screen.getByRole('heading', { name: 'Inspection summary' }).closest('section')!
    expect(within(summary).getByText('Synthetic evidence is insufficient.')).toBeTruthy()
    expect(within(summary).getByText('Reviewed')).toBeTruthy()
  })

  it('keeps multi-label findings in the summary and exposes degraded retrieval and print detail', async () => {
    vi.spyOn(api, 'inspection').mockResolvedValue({ ...fixture, report: { ...fixture.report,
      reference_status: 'unavailable', vision: { ...fixture.report.vision, observation: {
        ...fixture.report.vision.observation, bridge_component: 'Concrete pier', damage_types: ['crack', 'spalling'],
        visible_evidence: 'A surface line and a chipped edge.', raw_model_response: '<script>fixture</script>',
      } },
    } })
    open(`/inspections/${fixtureId}`)
    const summary = (await screen.findByRole('heading', { name: 'Inspection summary' })).closest('section')!
    for (const label of ['Crack', 'Spalling', 'Concrete pier', 'A surface line and a chipped edge.']) {
      expect(within(summary).getByText(label)).toBeTruthy()
    }
    expect(screen.getByText('Engineering references unavailable')).toBeTruthy()
    const trace = screen.getByText('Model provenance and technical trace').closest('details')!
    expect(trace.open).toBe(false)
    fireEvent(window, new Event('beforeprint'))
    expect(trace.open).toBe(true)
    expect(within(trace).getByText('<script>fixture</script>').tagName).toBe('PRE')
    fireEvent(window, new Event('afterprint'))
    expect(trace.open).toBe(false)
  })

  it('loads review history on disclosure and protects unsaved edits on navigation', async () => {
    vi.spyOn(api, 'reviewHistory').mockResolvedValue([{ review_id: 17, status: 'in_review', notes: 'Earlier notes.', updated_at_utc: time }])
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    open(`/inspections/${fixtureId}`)
    await screen.findByRole('heading', { name: 'Engineer review' })
    expect(api.reviewHistory).not.toHaveBeenCalled()
    const details = screen.getByText('Review history').closest('details')!
    fireEvent.click(details.querySelector('summary')!)
    expect(await screen.findByText('Earlier notes.')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Review notes'), { target: { value: 'Unsaved draft' } })
    fireEvent.click(screen.getAllByRole('link', { name: 'Inspection history' })[0])
    expect(confirm).toHaveBeenCalledOnce()
    expect(screen.getByLabelText('Review notes')).toHaveProperty('value', 'Unsaved draft')
  })

  it('preserves the full cited excerpt and shows its saved relationship', async () => {
    const excerpt = 'A long excerpt used only as an interface fixture. '.repeat(30).trim()
    const locator = 'Section 4.2'
    vi.spyOn(api, 'inspection').mockResolvedValue({ ...fixture, report: {
      ...fixture.report, reference_status: 'retrieved',
      retrieved_engineering_references: [{
        title: 'Example visual inspection guidance with a long descriptive title', source: 'catalog fixture',
        source_id: 'test-source', source_url: 'https://example.test/guide', locator, excerpt,
        author: 'Fixture', year: null, similarity_score: 0.65, category: 'guideline',
        damage_types: ['spalling'], provenance: 'synthetic', review_topic: null, review_position: null,
      }],
      reasoning: { status: 'attributed_context', explanation: 'Referenced by saved reasoning.', cautions: [], links: [
        { source_id: 'test-source', locator, category: 'guideline', relationship: 'shared_damage_tag', shared_damage_types: ['spalling'] },
      ] },
    } })
    open(`/inspections/${fixtureId}`)
    const panel = (await screen.findByText('Engineering references')).closest('details')!
    expect(panel.open).toBe(false)
    fireEvent.click(panel.querySelector('summary')!)
    expect(within(panel).getByText(excerpt)).toBeTruthy()
    expect(within(panel).getByText(locator, { exact: false })).toBeTruthy()
    expect(within(panel).getByText(/Shared damage tag \(Spalling\)/)).toBeTruthy()
    expect(within(panel).getByRole('link', { name: 'Open source' }).getAttribute('href')).toBe('https://example.test/guide')
  })

  it('downloads both report formats using the backend operation', async () => {
    const request = vi.spyOn(api, 'report').mockImplementation(async () => new Response('synthetic data'))
    const clicks = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
    vi.stubGlobal('URL', Object.assign(class extends URL {}, { createObjectURL: () => 'blob:report', revokeObjectURL: vi.fn() }))
    open(`/inspections/${fixtureId}`)
    fireEvent.click(await screen.findByRole('button', { name: 'Download JSON report' }))
    await waitFor(() => expect(clicks).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole('button', { name: 'Download Markdown report' }))
    await waitFor(() => expect(clicks).toHaveBeenCalledTimes(2))
    expect(request.mock.calls).toEqual([[fixtureId, 'json'], [fixtureId, 'markdown']])
  })

  it('renders active dimensions and only indexed categories as available', async () => {
    open('/knowledge')
    expect(await screen.findByText('384')).toBeTruthy()
    const card = screen.getByRole('heading', { name: 'Historical inspection case' }).closest('article')!
    expect(within(card).getByText('No indexed sections')).toBeTruthy()
  })

  it('shows the connection failure and offers a retry', async () => {
    vi.spyOn(api, 'page').mockRejectedValue(new Error('Inspection history unavailable.'))
    open('/inspections')
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Inspection history unavailable.Try again')
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy()
  })

  it('labels a frontend-only deployment and replaces the generic history error', async () => {
    const error = new ApiError('The inspection backend is not connected to this deployment.', 'api_not_connected', 404)
    vi.spyOn(api, 'me').mockRejectedValue(error)
    vi.spyOn(api, 'health').mockRejectedValue(error)
    vi.spyOn(api, 'system').mockRejectedValue(error)
    vi.spyOn(api, 'page').mockRejectedValue(error)
    vi.spyOn(api, 'statistics').mockRejectedValue(error)
    open('/')
    expect(await screen.findByRole('heading', { name: /Bridge inspection.*assessment/i })).toBeTruthy()
    expect(await screen.findByText('The inspection backend is not connected to this deployment.')).toBeTruthy()
    expect(api.page).not.toHaveBeenCalled()
    expect(api.statistics).not.toHaveBeenCalled()
  })
})
