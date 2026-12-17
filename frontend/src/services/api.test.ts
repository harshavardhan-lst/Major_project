import { afterEach, expect, it, vi } from 'vitest'
import { api, setCsrfToken } from './api'
import { defaultUploadLimits, inspectFile } from '../utils/imageUpload'

afterEach(() => { vi.unstubAllGlobals(); setCsrfToken() })

it('sends one multipart file and preserves an unavailable service error', async () => {
  const fetcher = vi.fn().mockResolvedValue(new Response(
    JSON.stringify({ error: { code: 'inference_unavailable', message: 'Inference unavailable.' } }), { status: 503 },
  ))
  vi.stubGlobal('fetch', fetcher)
  const file = new File(['synthetic'], 'synthetic.png', { type: 'image/png' })
  await expect(api.create(file, undefined, 'fixture-key')).rejects.toMatchObject({ status: 503, code: 'inference_unavailable', message: 'Inference unavailable.' })
  expect(fetcher.mock.calls[0][0]).toBe('/api/inspections')
  expect([...fetcher.mock.calls[0][1].body.keys()]).toEqual(['file'])
  expect(fetcher.mock.calls[0][1].headers.get('Idempotency-Key')).toBe('fixture-key')
})

it('maps a network failure to a readable API error', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('failed')))
  await expect(api.health()).rejects.toMatchObject({ code: 'network_error', message: expect.stringContaining('Unable to reach') })
})

it('sends the in-memory CSRF token for a cookie-authenticated mutation', async () => {
  const fetcher = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', fetcher)
  setCsrfToken('test-csrf')
  await api.logout()
  expect(fetcher.mock.calls[0][1].headers.get('X-CSRF-Token')).toBe('test-csrf')
  expect(fetcher.mock.calls[0][1].credentials).toBe('same-origin')
})

it('recognizes the missing API route on a frontend-only Vercel deployment', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('NOT_FOUND', {
    status: 404, headers: { 'x-vercel-error': 'NOT_FOUND' },
  })))
  await expect(api.health()).rejects.toMatchObject({ code: 'api_not_connected', status: 404 })
})

it('preserves an inspection not-found response from FastAPI', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
    error: { code: 'inspection_not_found', message: 'Inspection not found.' },
  }), { status: 404 })))
  await expect(api.inspection('missing')).rejects.toMatchObject({ code: 'inspection_not_found', status: 404 })
})

it('checks file signature and configured dimensions with synthetic inputs', async () => {
  const allowed = new File([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], 'synthetic.png', { type: 'image/png' })
  await expect(inspectFile(allowed, defaultUploadLimits, async () => [32, 32])).resolves.toEqual([32, 32])
  await expect(inspectFile(allowed, { ...defaultUploadLimits, max_edge: 16 }, async () => [32, 32])).rejects.toThrow('dimension limits')
  await expect(inspectFile(new File(['invalid'], 'synthetic.png'), defaultUploadLimits)).rejects.toThrow('does not match')
})
