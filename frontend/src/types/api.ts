export type Severity = 'Low' | 'Moderate' | 'High' | 'Uncertain'
export type InferenceMode = 'synthetic' | 'hosted_cuda' | 'remote_gpu' | 'remote_finetuned' | 'local_cpu_validation'
export type ServiceState = 'not_initialized' | 'initializing' | 'ready' | 'degraded' | 'unavailable' | 'failed'
export type InferenceStatus = ServiceState
export type RunKind = 'synthetic' | 'model'
export type ReviewStatus = 'pending' | 'in_review' | 'reviewed' | 'needs_follow_up'
export type KnowledgeState = 'initializing' | 'ready' | 'missing' | 'invalid' | 'failed' | 'degraded'

export interface Health {
  status: 'ok'
}

export type Role = 'engineer' | 'administrator'
export type AccountStatus = 'pending' | 'active' | 'inactive'
export interface UserProfile {
  user_id: string; email: string; full_name: string; role: Role; status: AccountStatus
  created_at: number; updated_at: number; last_login_at: number | null
}
export interface SessionInfo { user: UserProfile; csrf_token: string; expires_at: number }
export interface SecurityEvent {
  event_id: number; at: number; event_type: string; actor_id: string | null
  target_user_id: string | null; inspection_id: string | null; outcome: string; request_id: string
}
export interface LegacyRecord { inspection_id: string; inspected_at_utc: string }

export interface ModelInfo { name: string; revision: string }
export interface UploadLimits { max_bytes: number; max_edge: number; max_pixels: number }
export interface KnowledgeStatus {
  status: KnowledgeState
  explanation: string
  embedding_model: string
  index_state: ServiceState
  embedding_state: ServiceState
  source_count: number
  record_count: number
  categories: string[]
  embedding_dimensions: number | null
}
export interface LocalMemory {
  commit_available_bytes?: number | null
  available_bytes: number
  required_bytes: number
  can_start: boolean
}

export interface SystemInfo {
  inference_mode: InferenceMode
  inference_status: InferenceStatus
  synthetic: boolean
  model: ModelInfo
  knowledge: KnowledgeStatus
  upload_limits: UploadLimits
  readiness: Readiness
  inspection_timeout_seconds: number
  local_memory?: LocalMemory | null
  remote_gpu?: {
    connectivity: 'unknown' | 'connected' | 'unreachable'
    model: InferenceStatus
    code: string
    busy: boolean
  } | null
}

export interface Readiness {
  status: ServiceState
  database: ServiceState
  inference: ServiceState
  knowledge: ServiceState
  accepts_inspections: boolean
}

export interface Review { status: ReviewStatus; notes: string; updated_at_utc: string | null }
export interface ReviewHistoryEntry extends Review { review_id: number }
export interface ReviewUpdate { status?: ReviewStatus; notes?: string }

export interface InspectionSummary {
  inspection_id: string
  inspected_at_utc: string
  inference_mode: InferenceMode
  review_status: ReviewStatus
  image_filename: string
  run_kind: RunKind
  visual_severity: Severity
  damage_types: string[]
}
export interface InspectionPage { items: InspectionSummary[]; total: number; limit: number; offset: number }
export interface HistoryFilters {
  search?: string; run_kind?: RunKind; severity?: Severity; review_status?: ReviewStatus; inference_mode?: InferenceMode
}
export interface DashboardStatistics {
  total: number; reviewed: number; by_run_kind: Record<string, number>; by_severity: Record<string, number>
  by_damage: Record<string, number>; recent: InspectionSummary[]
}

export interface EngineeringReference {
  title: string
  source: string
  locator: string
  source_id: string
  category: string
  excerpt: string
  source_url: string | null
  similarity_score: number | null
  author: string
  year: number | null
  damage_types: string[]
  provenance: string
  review_topic: string | null
  review_position: string | null
}
export interface Observation {
  bridge_component: string | null
  damage_types: string[]
  damage_location: string | null
  visible_evidence: string | null
  uncertainty_reason: string | null
  raw_model_response: string
  response_status: string
}
export interface ObservationAttempt {
  prompt_variant: string
  raw_response: string | null
  status: string
  validation_reason: string | null
}
export interface EvidenceReasoning {
  status: string
  explanation: string
  links: { source_id: string; locator: string; category: string; relationship: string; shared_damage_types: string[] }[]
  cautions: string[]
}
export interface TargetReview {
  predictions: Record<string, 'yes' | 'no' | 'uncertain'>
  view_quality: 'clear' | 'limited' | 'uncertain'
  unresolved_damage_types?: string[]
  screening_notes?: Record<string, string> | null
  findings?: {
    damage_type: string
    bridge_component: string | null
    damage_location: string | null
    visual_extent: string
    visible_span: string | null
    visual_severity: { level: Severity; justification: string }
    visual_attributes?: {
      extent: 'localized' | 'distributed' | 'widespread' | 'uncertain'
      appearance: 'superficial' | 'pronounced' | 'uncertain'
      location: string | null
      evidence: string | null
    } | null
  }[]
}

export interface Report {
  schema_version: number
  inspection_id: string
  inspected_at_utc: string
  run_kind: RunKind
  inference_mode: InferenceMode
  inference_provenance: string
  adapter_sha256?: string
  image_sha256?: string
  visual_extent?: string
  target_review?: TargetReview
  image: { filename: string; oriented_dimensions: [number, number]; processed_dimensions: [number, number]; color_mode: string }
  model: ModelInfo
  vision: { observation: Observation; attempts: ObservationAttempt[] }
  visual_severity: { level: Severity; justification: string; rules_fired: string[]; rubric_version: string; supporting_visible_evidence: string | null }
  limitations: string[]
  inspection_concerns: string[]
  suggested_inspection_follow_up: string
  reference_status: string
  retrieved_engineering_references: EngineeringReference[]
  reasoning: EvidenceReasoning | null
  human_inspector_review_required: true
}
export interface Inspection { report: Report; review: Review }
export type ComparisonCitation = Pick<EngineeringReference, 'title' | 'source' | 'locator' | 'excerpt' | 'source_url'>
export interface ComparisonFinding {
  inspection_id: string; image_filename: string | null; run_kind: RunKind; level: Severity; visual_rationale: string
  damage_types: string[]; bridge_component: string | null; damage_location: string | null
  visual_extent: 'Localized' | 'Distributed' | 'Widespread' | 'Uncertain'; visible_evidence: string | null
  target_review?: TargetReview
  uncertainty_reason: string | null; limitations: string[]; reference_status: string; citations: ComparisonCitation[]
}
export interface PhotoScreen {
  score: number; count: number; screening_level: string
  supported: string[]; additional_candidates: string[]
  references: {
    title: string | null; locator: string; excerpt: string | null; url: string; damage_types: string[]
    reference_scope?: string | null; scope_note?: string | null
  }[]
}
export interface VisualScreening {
  method: string; scope: string; A: PhotoScreen; B: PhotoScreen
  priority: 'A_FIRST' | 'B_FIRST' | 'EQUAL'
  explanation: [string, string, string]
}
export interface InspectionComparison {
  visual_screening?: VisualScreening
  screening_error?: string
  explanation?: [string, string, string]
  status: 'suggested' | 'tie' | 'review_required'; higher_review_priority: string | null
  inspections: [ComparisonFinding, ComparisonFinding]; reason: string; human_inspector_review_required: true
}
export type ReportFormat = 'json' | 'markdown'
