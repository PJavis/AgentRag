import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { searchApi } from '@/lib/api/search'
import apiClient from '@/lib/api/client'
import SearchPage from './page'

const url = vi.hoisted(() => ({ params: new URLSearchParams() }))
vi.mock('next/navigation', () => ({
  useSearchParams: () => url.params,
  usePathname: () => '/search',
  useRouter: () => ({ push: vi.fn() }),
}))
vi.mock('@/lib/hooks/use-translation', () => ({
  useTranslation: () => ({ t: (key: string) => key === 'searchPage.noResultsFor' ? `${key} {query}` : key }),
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

// Opening a document or a note adds modal= and id= to the address, and closing it takes them away.
it.each([
  ['ask', () => asked(), 'searchPage.ask'],
  ['search', () => searched(), 'common.accessibility.searchKBBtn'],
])('leaves a later question alone when a document is opened and closed (%s)', async (mode, sent, button) => {
  const go = arrive(`q=aspirin&mode=${mode}&at=1`)
  await settle()
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'warfarin' } })
  fireEvent.click(screen.getByRole('button', { name: button }))
  await settle()
  go(`q=aspirin&mode=${mode}&at=1&modal=source&id=s1`)
  await settle()
  go(`q=aspirin&mode=${mode}&at=1`)
  await settle()
  expect(sent()).toEqual(['aspirin', 'warfarin'])
  expect(screen.getByRole('textbox')).toHaveValue('warfarin')
})

it('names a saved answer after its own question, not after the one being typed', async () => {
  vi.spyOn(apiClient, 'get').mockResolvedValue({ data: [{ id: 'n', name: 'Nội tiết' }] })
  const save = vi.spyOn(apiClient, 'post').mockResolvedValue({ data: {} })
  arrive('q=aspirin&mode=ask')
  fireEvent.click(await screen.findByRole('button', { name: 'searchPage.saveToNotebooks' }))
  fireEvent.change(screen.getByLabelText('common.accessibility.enterQuestion'), { target: { value: 'warfarin' } })
  fireEvent.click(await screen.findByText('Nội tiết'))
  fireEvent.click(screen.getByRole('button', { name: 'searchPage.saveToNotebook' }))
  await waitFor(() => expect(save).toHaveBeenCalled())
  expect(save.mock.calls[0][1]).toMatchObject({ title: 'aspirin', content: 'Về aspirin' })
})

it('says for which words nothing was found, not which are being typed', async () => {
  arrive('q=aspirin&mode=search')
  const nothing = await screen.findByText('searchPage.noResultsFor aspirin')
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'warfarin' } })
  expect(nothing).toHaveTextContent('noResultsFor aspirin')
})

it('has something to click for a note without a title, like every saved answer', async () => {
  const note = { id: 'a', title: null, parent_id: 'note:a', final_score: null, matches: [], type: 'note' as const, created: '', updated: '' }
  vi.mocked(searchApi.search).mockResolvedValue({ results: [note], total_count: 1, search_type: 'text' })
  arrive('q=aspirin&mode=search')
  expect(await screen.findByRole('button', { name: 'sources.untitledNote' })).toBeInTheDocument()
})
