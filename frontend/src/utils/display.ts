import type { InferenceMode, ReviewStatus, Severity } from '../types/api'

export const severityOrder: Severity[] = ['Low', 'Moderate', 'High', 'Uncertain']
export const reviewLabels: Record<ReviewStatus, string> = {
  pending: 'Pending', in_review: 'In review', reviewed: 'Reviewed', needs_follow_up: 'Needs follow-up',
}
export const modeLabels: Record<InferenceMode, string> = {
  synthetic: 'Synthetic', hosted_cuda: 'Hosted CUDA · pretrained', remote_gpu: 'Remote Qwen · pretrained',
  local_cpu_validation: 'Local Qwen (validation only)',
  remote_finetuned: 'Remote Qwen · fine-tuned',
}
export const categoryLabels: Record<string, string> = {
  guideline: 'Engineering guideline', historical_case: 'Historical inspection case', general_knowledge: 'General inspection knowledge',
}
export const labelText = (key: string) =>
  ({ exposed_reinforcement: 'Exposed reinforcement', no_visible_damage: 'No visible damage' })[key as 'exposed_reinforcement'] ??
  key.replaceAll('_', ' ').replace(/^./, (letter) => letter.toUpperCase())

export const shortId = (id: string) => id.slice(0, 8).toUpperCase()
const dateFormat = new Intl.DateTimeFormat('en-IN', { dateStyle: 'medium', timeStyle: 'short' })
export function displayDate(value: string | null) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.valueOf()) ? value : dateFormat.format(date)
}

export function formatBytes(size: number) {
  return size >= 1024 ** 2 ? `${(size / 1024 ** 2).toFixed(1)} MB` : `${Math.max(1, Math.round(size / 1024))} KB`
}

export function safeSourceUrl(value: string | null) {
  if (!value) return undefined
  try {
    const url = new URL(value)
    return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url.href : undefined
  } catch { return undefined }
}
export const serviceLabels = {
  not_initialized: 'Not initialized', initializing: 'Initializing', ready: 'Ready',
  degraded: 'Degraded', unavailable: 'Unavailable', failed: 'Failed',
} as const
