import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { searchApi } from '@/lib/api/search'
import SearchPage from './page'

const url = vi.hoisted(() => ({ params: new URLSearchParams() }))
vi.mock('next/navigation', () => ({
  useSearchParams: () => url.params,
  usePathname: () => '/search',
  useRouter: () => ({ push: vi.fn() }),
}))
vi.mock('@/components/layout/AppShell', () => ({ AppShell: ({ children }: { children: ReactNode }) => children }))
vi.mock('@/lib/api/search', () => ({ searchApi: { search: vi.fn(), askKnowledgeBase: vi.fn() } }))

const answer = (text: string) => new Response(`data: ${JSON.stringify({ type: 'answer', content: text })}\n\n`).body!
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 20)) })

beforeEach(() => {
  vi.mocked(searchApi.search).mockReset().mockResolvedValue({ results: [], total_count: 0, search_type: 'text' })
  vi.mocked(searchApi.askKnowledgeBase).mockReset().mockImplementation(async ({ question }) => answer(`Về ${question}`))
})

const arrive = (params: string) => {
  url.params = new URLSearchParams(params)
  const client = new QueryClient()
  const page = () => <QueryClientProvider client={client}><SearchPage /></QueryClientProvider>
  const { rerender } = render(page())
  return (next: string) => { url.params = new URLSearchParams(next); rerender(page()) }
}

const asked = () => vi.mocked(searchApi.askKnowledgeBase).mock.calls.map(([p]) => p.question)
const searched = () => vi.mocked(searchApi.search).mock.calls.map(([p]) => p.query)

it('asks the question of the address once, and the next one from the palette', async () => {
  const go = arrive('q=aspirin&mode=ask')
  await settle()
  expect(asked()).toEqual(['aspirin'])
  await waitFor(() => expect(screen.getByText('Về aspirin')).toBeInTheDocument())

  go('q=aspirin&mode=ask&at=2') // the palette once more, with the same words
  await settle()
  go('q=warfarin&mode=ask&at=3')
  await settle()
  expect(asked()).toEqual(['aspirin', 'aspirin', 'warfarin'])
  expect(screen.getByRole('textbox')).toHaveValue('warfarin')
})

it('searches for the words of the address once, also when the mode changes', async () => {
  const go = arrive('q=aspirin&mode=search')
  await settle()
  expect(searched()).toEqual(['aspirin'])

  go('q=aspirin&mode=ask')
  await settle()
  go('q=warfarin&mode=search')
  await settle()
  expect(asked()).toEqual(['aspirin'])
  expect(searched()).toEqual(['aspirin', 'warfarin'])
})

it('has something to click for a note without a title, like every saved answer', async () => {
  const note = { id: 'a', title: null, parent_id: 'note:a', final_score: null, matches: [], type: 'note' as const, created: '', updated: '' }
  vi.mocked(searchApi.search).mockResolvedValue({ results: [note], total_count: 1, search_type: 'text' })
  arrive('q=aspirin&mode=search')
  expect(await screen.findByRole('button', { name: 'sources.untitledNote' })).toBeInTheDocument()
})
