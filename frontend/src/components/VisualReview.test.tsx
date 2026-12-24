import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import type { ComparisonFinding, InspectionComparison } from '../types/api'
import { api } from '../services/api'
import { VisualReview } from './VisualReview'

const item: ComparisonFinding = {
  inspection_id: 'first', image_filename: null, run_kind: 'model', level: 'Uncertain',
  visual_rationale: 'Limited view', damage_types: ['crack'], bridge_component: null, damage_location: null,
  visual_extent: 'Uncertain', visible_evidence: 'Crack in surface', uncertainty_reason: 'Limited view',
  limitations: [], reference_status: 'unavailable', citations: [],
}
const pair: InspectionComparison = {
  status: 'review_required', higher_review_priority: null, human_inspector_review_required: true,
  reason: 'Review required', inspections: [item, { ...item, inspection_id: 'second' }],
}

it('starts unconfirmed, sends separate observations and invalidates stale review results', async () => {
  const post = vi.spyOn(api, 'reviewComparison').mockResolvedValue(pair)
  const { unmount } = render(<VisualReview comparison={pair} />)
  try {
    fireEvent.click(screen.getByText('Engineer-Assisted Assessment'))
    expect(screen.getAllByRole('checkbox').every(box => (box as HTMLInputElement).disabled)).toBe(true)
    fireEvent.change(screen.getAllByLabelText('Position in view')[0], { target: { value: 'upper' } })
    fireEvent.click(screen.getByText('Compare engineer observations'))
    await waitFor(() => expect(post).toHaveBeenCalledOnce())
    const fields = { location: 'uncertain', effect: 'uncertain', extent: 'uncertain' }
    expect(post.mock.calls[0][0]).toEqual([
      { inspection_id: 'first', confirmed: false, findings: { crack: { ...fields, location: 'upper' } } },
      { inspection_id: 'second', confirmed: false, findings: { crack: fields } },
    ])
    await screen.findByText(/Engineer-assisted result/)
    fireEvent.change(screen.getAllByLabelText('Spread on visible surface')[0], { target: { value: 'localized' } })
    fireEvent.change(screen.getAllByLabelText('Visible material effect')[0], { target: { value: 'hairline' } })
    expect(screen.queryByText(/Engineer-assisted result/)).toBeNull()
    fireEvent.click(screen.getAllByRole('checkbox')[0])
    expect((screen.getAllByRole('checkbox')[0] as HTMLInputElement).checked).toBe(true)
    fireEvent.change(screen.getAllByLabelText('Position in view')[0], { target: { value: 'lower' } })
    expect(screen.getAllByRole('checkbox').map(box => (box as HTMLInputElement).checked)).toEqual([false, false])
  } finally { unmount(); post.mockRestore() }
})
