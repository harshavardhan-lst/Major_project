import type { TargetReview } from '../types/api'
import { labelText } from '../utils/display'

export function CandidateReview({ review, screened }: { review?: TargetReview; screened: string[] }) {
  if (!review) return null
  const held = Object.keys(review.predictions).filter(key =>
    review.predictions[key] === 'yes' && !screened.includes(key))
  if (!held.length) return null
  return <aside className="muted-note" aria-label="Detector candidates requiring review">
    <strong>Detected but not confirmed by visual screening</strong>
    <ul>{held.map(key => <li key={key}>{labelText(key)} — {review.screening_notes?.[key] ??
      'This record has no detailed screening reason.'}</li>)}</ul>
    Check the original photo. These candidates are neither confirmed findings nor evidence of absence.
  </aside>
}
