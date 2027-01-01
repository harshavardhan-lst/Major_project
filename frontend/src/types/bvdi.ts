import type { Severity } from './api'

export const damageClasses = ['crack', 'corrosion', 'spalling', 'exposed_reinforcement'] as const
export type Damage = typeof damageClasses[number]
export type Pair<T> = [T, T]
export type Interval = Pair<string> | null

export interface Mask {
  mask: string
  pixels: number
  fraction: number
  supported: boolean
  components: number
  largest_share: number | null
  dispersion: number | null
  skeleton?: { pixels: number; endpoint_pixels: number } | null
}

export interface Diagnostics {
  suggested: string[]
  supported: string[]
  component: string | null
  location: string | null
  view_quality?: 'clear' | 'limited' | 'uncertain' | null
  status: string
  diagnostic: null | {
    width: number
    height: number
    classes: Partial<Record<Damage, Mask>>
    union_pixels: number
    frame_fraction: number
    shared_pixels: number
    triple_pixels: number
    component_coverage: number | null
    pairwise_overlap?: { classes: string[]; intersection_pixels: number; iou: number | null }[]
  }
}

export interface Finding {
  id: string
  damage: Damage
  presence: 'present' | 'absent' | 'unresolved'
  extent: 1 | 2 | 3 | null
  effect: 1 | 2 | null
  location: string
  contradictory: boolean
  confirmed: boolean
}

export interface Photo {
  inspection_id: string
  visibility: 'adequate' | 'limited' | 'poor' | 'unknown'
  findings: Finding[]
}

export interface BvdiInputs {
  photos: Pair<Photo>
  comparable: boolean
  confirmed: boolean
  save: boolean
}

export interface PhotoResult {
  clarification?: { id: string; field: 'extent' | 'effect' } | null
  grade: Severity
  interval: Interval
  missing: string[]
  findings: { id: string; damage: Damage; interval: Interval; preview_interval: Interval; missing?: string[] }[]
}

export interface BvdiResult {
  preliminary?: Preliminary
  version: string
  photos: Pair<PhotoResult>
  priority: 'A_FIRST' | 'B_FIRST' | 'EQUAL' | 'INSUFFICIENT'
  explanation: string[]
  rules: string[]
  saved: boolean
  reviewed_at: string | null
}

export interface EvidenceCard {
  component: string | null
  view: string | null
  gap: string | null
  range: Interval
  unresolved: Damage[]
  rows: {
    damage: Damage; screened: boolean; detector: string | null; region: string | null
    adapter_check?: { status: string; feature: string | null; zone: string | null } | null
    display_cue?: string | null; candidate_zone?: string | null; reported_zone?: string | null; cue: string | null; conflict: boolean; note: string | null; location: string | null
    extent: string | null; effect: string | null; features: string[]; attribute_evidence: string | null
  }[]
  guidance: { damage: Damage; locator: string; url: string; title: string; check: string; excerpt: string }[]
}
export interface Preliminary {
  photo_check?: {
    photos: Pair<{ grade: string; cue?: string; reference?: EvidenceCard['guidance'][number] | null } | null>
    outcome: 'A_FIRST' | 'B_FIRST' | 'EQUAL' | 'INSUFFICIENT'
    explanation: string[]
  }
  field_check?: {
    side: 'A' | 'B'; protocol: string; section: string; url?: string; question: string; action: string; limitation: string
  } | null
  version: string
  outcome: BvdiResult['priority']
  basis: 'engineer' | 'screened_model'
  explanation: [string, string, string]
  cards: Pair<EvidenceCard>
}

export type SavedBvdi = BvdiResult & { inputs: BvdiInputs }
