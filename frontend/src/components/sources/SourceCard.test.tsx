import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import type { SourceListResponse } from '@/lib/types/api'
import { SourceCard } from './SourceCard'

const status = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api/sources', () => ({ sourcesApi: { status } }))

const show = (state: string, onQuickSummary?: (sourceId: string, title: string) => void) => render(
  <QueryClientProvider client={new QueryClient()}>
    <SourceCard
      source={{ id: 'a', title: 'Phác đồ', asset: null, insights_count: 0, status: state } as SourceListResponse}
      onQuickSummary={onQuickSummary}
    />
  </QueryClientProvider>
)

beforeEach(() => status.mockReset())

it('says why an upload failed, also after a reload', async () => {
  status.mockResolvedValue({ status: 'failed', message: 'No readable text was found' })
  show('failed')
  expect(await screen.findByText('No readable text was found')).toBeTruthy()
})

it('does not show an upload as finished while it is being read', async () => {
  status.mockResolvedValue({ status: 'processing', message: '' })
  const { container } = show('processing')
  expect(container.querySelector('.animate-spin')).toBeTruthy()
  // It asks again until the upload is done.
  await vi.waitFor(() => expect(status.mock.calls.length).toBeGreaterThan(1), { timeout: 4000 })
})

it('names the type of a source, not the button that adds one', () => {
  status.mockResolvedValue({ status: 'completed', message: '' })
  show('completed')
  expect(screen.getByText('sources.type.text')).toBeInTheDocument()
})

it('says which source a quick summary is about', () => {
  status.mockResolvedValue({ status: 'completed', message: '' })
  const summarize = vi.fn()
  show('completed', summarize)
  fireEvent.keyDown(screen.getAllByRole('button').at(-1)!, { key: 'Enter' })
  fireEvent.click(screen.getByText('Tóm tắt nhanh'))
  expect(summarize).toHaveBeenCalledWith('a', 'Phác đồ')
})
