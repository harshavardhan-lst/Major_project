import { render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import { CandidateReview } from './CandidateReview'
import type { TargetReview } from '../types/api'

it('separates withheld positives from findings, negative answers and abstentions', () => {
  const review: TargetReview = { predictions: { corrosion: 'yes', crack: 'yes', spalling: 'no', exposed_reinforcement: 'uncertain' },
    view_quality: 'limited', screening_notes: { corrosion: 'Conflicting observations.' } }
  const { rerender, unmount } = render(<CandidateReview review={review} screened={['crack']} />)
  expect(screen.getByRole('listitem').textContent).toBe('Corrosion — Conflicting observations.')
  rerender(<CandidateReview review={{ ...review, screening_notes: null }} screened={['crack']} />)
  expect(screen.getByText(/no detailed screening reason/)).toBeTruthy()
  rerender(<CandidateReview review={review} screened={['crack', 'corrosion']} />)
  expect(screen.queryByRole('listitem')).toBeNull()
  unmount()
})
