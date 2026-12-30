import type { DashboardStatistics, Health, HistoryFilters, Inspection, InspectionComparison, InspectionPage, KnowledgeStatus, LegacyRecord, ReportFormat, Review, ReviewUpdate, Role, RunKind, SecurityEvent, SessionInfo, SystemInfo, UserProfile } from '../types/api'
import type { BvdiInputs, BvdiResult, Diagnostics, SavedBvdi } from '../types/bvdi'

let csrfToken: string | undefined
export const sessionExpired = 'bridge:session-expired'
export function setCsrfToken(value?: string) { csrfToken = value }

export class ApiError extends Error {
  constructor(message: string, public readonly code: string, public readonly status?: number) {
    super(message)
    this.name = 'ApiError'
  }
}

// Only repeat safe reads. One extra attempt shares the original deadline.
async function fetchWithRetry(path: string, init: RequestInit, signal: AbortSignal) {
  const send = () => fetch(path, { ...init, signal, credentials: 'same-origin' })
  if ((init.method ?? 'GET') !== 'GET') return send()
  try {
    const response = await send()
    if (![502, 503, 504].includes(response.status) || response.headers.has('Retry-After')) return response
    await response.body?.cancel()
  } catch (error) {
    if (!(error instanceof TypeError) || signal.aborted || !navigator.onLine) throw error
  }
  await new Promise(resolve => setTimeout(resolve, 250))
  signal.throwIfAborted()
  return send()
}

async function request<T>(path: string, decode: (response: Response) => Promise<T>, init: RequestInit = {}, timeout = 12_000) {
  const deadline = AbortSignal.timeout(timeout)
  const signal = init.signal ? AbortSignal.any([deadline, init.signal]) : deadline
  try {
    const headers = new Headers(init.headers)
    const mutation = init.method && !['GET', 'HEAD'].includes(init.method)
    if (mutation && csrfToken) headers.set('X-CSRF-Token', csrfToken)
    const response = await fetchWithRetry(`/api${path}`, { ...init, headers }, signal)
    if (!response.ok) {
      const body = await response.json().catch(() => null) as { error?: { message?: string; code?: string } } | null
      if (response.status === 404 && response.headers.get('x-vercel-error') === 'NOT_FOUND' && !body?.error?.code) {
        throw new ApiError('The inspection backend is not connected to this deployment.', 'api_not_connected', 404)
      }
      if (path.startsWith('/auth/') && !body?.error?.code && [502, 503, 504].includes(response.status)) {
        throw new ApiError('The sign-in server is unavailable. Start the backend and try again.', 'auth_unavailable', response.status)
      }
      if (response.status === 401 && !['/auth/login', '/auth/me'].includes(path)) {
        window.dispatchEvent(new Event(sessionExpired))
      }
      throw new ApiError(
        body?.error?.message || (response.status === 503 ? 'The inspection service is unavailable.' : 'The request could not be completed.'),
        body?.error?.code || 'request_failed', response.status,
      )
    }
    return await decode(response)
  } catch (error) {
    if (init.signal?.aborted) throw error
    if (deadline.aborted) {
      const message = path === '/inspections' && init.method === 'POST'
        ? 'Analysis did not respond in time. Retry this selection to recover the result if it was saved.'
        : 'The backend did not respond in time. Try again.'
      throw new ApiError(message, 'timeout')
    }
    if (error instanceof ApiError) throw error
    throw new ApiError('Unable to reach the inspection backend. Check that the server is running.', 'network_error')
  }
}

function json<T>(path: string, init?: RequestInit, timeout?: number) {
  return request<T>(path, (response) => response.json().catch(() => {
    throw new ApiError('The backend returned an unexpected response.', 'invalid_response', response.status)
  }), init, timeout)
}

const idPath = (id: string) => `/inspections/${encodeURIComponent(id)}`
const payload = (body: object, method = 'POST') => ({
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})

export const api = {
  googleAvailability: (signal?: AbortSignal) => json<{ enabled: boolean }>('/auth/google/availability', { signal }),
  startGoogle: () => json<{ authorization_url: string }>('/auth/google/start', { method: 'POST' }),
  me: (signal?: AbortSignal) => json<SessionInfo>('/auth/me', { signal }),
  login: (email: string, password: string) => json<SessionInfo>('/auth/login', payload({ email, password })),
  register: (full_name: string, email: string, password: string) =>
    json<{ message: string }>('/auth/register', payload({ full_name, email, password })),
  logout: () => request('/auth/logout', async () => undefined, { method: 'POST' }),
  changePassword: (current_password: string, new_password: string) =>
    json<SessionInfo>('/auth/change-password', payload({ current_password, new_password })),
  users: (offset: number, signal?: AbortSignal) => json<UserProfile[]>(`/admin/users?offset=${offset}`, { signal }),
  updateAccount: (id: string, update: { status?: 'active' | 'inactive'; role?: Role }) =>
    json<UserProfile>(`/admin/users/${encodeURIComponent(id)}`, payload(update, 'PATCH')),
  audit: (offset: number, signal?: AbortSignal) => json<SecurityEvent[]>(`/admin/audit?offset=${offset}`, { signal }),
  legacy: (offset: number, signal?: AbortSignal) => json<LegacyRecord[]>(`/admin/legacy-inspections?offset=${offset}`, { signal }),
  assignLegacy: (id: string, engineer_id: string) => request(
    `/admin/legacy-inspections/${encodeURIComponent(id)}/assign`, async () => undefined, payload({ engineer_id }),
  ),
  health: (signal?: AbortSignal) => json<Health>('/health', { signal }),
  system: (signal?: AbortSignal) => json<SystemInfo>('/system/info', { signal }),
  progress: (key: string, signal: AbortSignal) =>
    json<{stage: string | null}>('/inspection-progress', { signal, headers: { 'Idempotency-Key': key } }, 3000),
  knowledge: (signal?: AbortSignal) => json<KnowledgeStatus>('/knowledge/status', { signal }),
  page: (limit: number, offset: number, signal?: AbortSignal, filters: HistoryFilters = {}) => {
    const query = new URLSearchParams({ limit: String(limit), offset: String(offset) })
    for (const [name, value] of Object.entries(filters)) if (value) query.set(name, value)
    return json<InspectionPage>(`/inspections?${query}`, { signal })
  },
  statistics: (scope: 'all' | RunKind, signal?: AbortSignal) =>
    json<DashboardStatistics>(scope === 'all' ? '/inspections/statistics' : `/inspections/statistics?run_kind=${scope}`, { signal }),
  inspection: (id: string, signal?: AbortSignal) => json<Inspection>(idPath(id), { signal }),
  diagnostics: (id: string, signal?: AbortSignal) =>
    json<Diagnostics>(`${idPath(id)}/diagnostics`, { signal }, 30_000),
  savedBvdi: (first_id: string, second_id: string, signal?: AbortSignal) =>
    json<SavedBvdi | null>(`/bvdi?${new URLSearchParams({ first_id, second_id })}`, { signal }),
  bvdi: (inputs: BvdiInputs, signal?: AbortSignal) =>
    json<BvdiResult>('/bvdi', { ...payload(inputs), signal }),
  compare: (first_id: string, second_id: string, signal?: AbortSignal) =>
    json<InspectionComparison>(`/inspections/compare?${new URLSearchParams({ first_id, second_id })}`, { signal }),
  reviewComparison: (reviews: unknown[]) => json<InspectionComparison>('/inspections/compare/review', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(reviews),
  }),
  create: (file: File, signal?: AbortSignal, key?: string, serverTimeout = 120) => {
    const form = new FormData()
    form.append('file', file, file.name)
    const headers = key ? { 'Idempotency-Key': key } : undefined
    return json<Inspection>('/inspections', { method: 'POST', body: form, signal, headers }, (serverTimeout + 5) * 1000)
  },
  updateReview: (id: string, update: ReviewUpdate) => json<Review>(`${idPath(id)}/review`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(update),
  }),
  reviewHistory: (id: string, offset: number, signal?: AbortSignal) =>
    json<import('../types/api').ReviewHistoryEntry[]>(`${idPath(id)}/review/history?limit=21&offset=${offset}`, { signal }),
  report: (id: string, format: ReportFormat) => request(`${idPath(id)}/report/${format}`, async (response) => response),
}

export async function downloadReport(id: string, format: ReportFormat) {
  const response = await api.report(id, format)
  const url = URL.createObjectURL(await response.blob())
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `inspection_${id}.${format === 'markdown' ? 'md' : 'json'}`
  document.body.append(anchor)
  try {
    anchor.click()
  } finally {
    anchor.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}

export function errorText(error: unknown) {
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}
