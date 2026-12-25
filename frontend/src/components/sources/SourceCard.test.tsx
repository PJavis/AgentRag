import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import type { SourceListResponse } from '@/lib/types/api'
import { SourceCard } from './SourceCard'

const show = (status: string, more: Partial<SourceListResponse> = {}, onQuickSummary?: (sourceId: string, title: string) => void) => render(
  <SourceCard
    source={{ id: 'a', title: 'Phác đồ', asset: null, insights_count: 0, status, ...more } as SourceListResponse}
    onQuickSummary={onQuickSummary}
  />
)

it('says why an upload failed', () => {
  show('failed', { message: 'No readable text was found' })
  expect(screen.getByText('sources.statusFailed')).toBeInTheDocument()
  expect(screen.getByText('No readable text was found')).toBeInTheDocument()
})

it('does not show an upload as finished while it is being read', () => {
  const { container } = show('processing')
  expect(screen.getByText('sources.statusProcessing')).toBeInTheDocument()
  expect(container.querySelector('.animate-spin')).toBeTruthy()
})

it('shows no state on a finished source, only its type', () => {
  show('completed')
  expect(screen.queryByText(/sources\.status/)).toBeNull()
  // The type of the source, not the button that adds one.
  expect(screen.getByText('sources.type.text')).toBeInTheDocument()
})

it('says which source a quick summary is about', () => {
  const summarize = vi.fn()
  show('completed', {}, summarize)
  fireEvent.keyDown(screen.getAllByRole('button').at(-1)!, { key: 'Enter' })
  fireEvent.click(screen.getByText('Tóm tắt nhanh'))
  expect(summarize).toHaveBeenCalledWith('a', 'Phác đồ')
})
