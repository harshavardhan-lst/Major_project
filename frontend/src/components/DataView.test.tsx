import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import DataView from './DataView'

it('exposes one loading, retryable error, empty or loaded view at a time', () => {
  const retry = vi.fn()
  const view = (loading: boolean, empty: boolean, error?: string) =>
    <DataView state={{ loading, retry, error }} empty={empty} label="Fetching">Reports</DataView>
  const ui = render(view(true, true))
  expect(screen.getByRole('status').getAttribute('aria-label')).toBe('Fetching')
  ui.rerender(view(false, true, 'Failed'))
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
  expect(retry).toHaveBeenCalledOnce()
  ui.rerender(view(false, true))
  expect(screen.getByText('No data available')).toBeTruthy()
  expect(screen.queryByText('Reports')).toBeNull()
  ui.rerender(view(false, false))
  expect(screen.getByText('Reports')).toBeTruthy()
  ui.unmount()
})
