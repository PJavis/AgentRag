import { onlineManager, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { AxiosError, type AxiosAdapter } from 'axios'
import { startTransition, use, useEffect, useState } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import { useDeleteNote, useUpdateNote } from '@/lib/hooks/use-notes'
import { ModalProvider } from './ModalProvider'

const address = vi.hoisted(() => ({ params: new URLSearchParams(), push: vi.fn() }))
/** Every text that the editor was given, even if only for a moment. */
const given = vi.hoisted(() => [] as string[])
vi.mock('next/navigation', () => ({
  useRouter: () => address, usePathname: () => '/search', useSearchParams: () => address.params,
}))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.mock('@/components/ui/markdown-editor', () => ({
  MarkdownEditor: ({ value, onChange }: { value: string; onChange: (value: string) => void }) => {
    given.push(value)
    return <textarea aria-label="content" value={value} onChange={(e) => onChange(e.target.value)} />
  },
}))

const id = '8281001d-fb57-4a78-bbe1-a35f5763f718'
let stored: Record<string, Record<string, string>>
let clock = 0
const now = () => new Date(++clock).toISOString()

// Like the server, which finds a note or an insight by its id and by nothing else
beforeEach(() => {
  address.push.mockClear()
  stored = {
    [`/notes/${id}`]: { id, title: 'Liều metformin', content: 'Khởi đầu 500 mg', updated: now() },
    [`/insights/${id}`]: { id, insight_type: 'Tóm tắt', content: 'Chống chỉ định khi eGFR dưới 30' },
  }
  apiClient.defaults.adapter = async (config) => {
    const row = stored[config.url!]
    const answer = { status: row ? 200 : 404, statusText: '', headers: {}, config, data: row ?? { detail: 'Not found' } }
    if (!row) throw new AxiosError('Request failed', undefined, config, null, answer)
    if (config.method === 'put') Object.assign(row, JSON.parse(config.data), { updated: now() })
    return { ...answer, data: { ...row } }
  }
})

/** Holds back the answers to requests with this method until the returned function is called. */
function hold(method: string) {
  const server = apiClient.defaults.adapter as AxiosAdapter
  let answer = () => {}
  const held = new Promise<void>((resolve) => { answer = resolve })
  apiClient.defaults.adapter = async (config) => {
    const response = await server(config)
    if (config.method === method) await held
    return response
  }
  return answer
}

const moment = () => act(() => new Promise((resolve) => setTimeout(resolve, 20)))

/** What the router of Next does with a page: it stays until the next one is loaded, and Back gives that one up. */
let loadNextPage: (loading?: Promise<void>) => void
function Page() {
  const [loading, setLoading] = useState<Promise<void>>()
  useEffect(() => { loadNextPage = (loading) => startTransition(() => setLoading(loading)) }, [])
  if (loading) use(loading)
  return <ModalProvider />
}

function show(modal?: string) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const page = () => <QueryClientProvider client={queryClient}><Page /></QueryClientProvider>
  address.params = new URLSearchParams(modal ? { modal, id } : {})
  const { rerender } = render(page())
  return {
    queryClient,
    drawAgain: () => rerender(page()),
    goTo: (params: Record<string, string>) => {
      address.params = new URLSearchParams(params)
      rerender(page())
    },
  }
}

// Its editor was empty, and saving a note failed everywhere.
it('opens a note from the search page and saves it', async () => {
  const { queryClient } = show('note')
  queryClient.setQueryData(['notes', 'its-notebook'], [])
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Khởi đầu 500 mg'))

  fireEvent.change(screen.getByLabelText('content'), { target: { value: 'Tối đa 2000 mg' } })
  fireEvent.click(screen.getByText('Liều metformin'))
  fireEvent.change(screen.getByPlaceholderText('sources.addTitle'), { target: { value: '' } })
  fireEvent.blur(screen.getByPlaceholderText('sources.addTitle'))
  fireEvent.click(screen.getByRole('button', { name: 'sources.saveNote' }))
  await waitFor(() => expect(stored[`/notes/${id}`]).toMatchObject({ title: '', content: 'Tối đa 2000 mg' }))
  await waitFor(() => expect(address.push).toHaveBeenCalledWith('/search?', { scroll: false }))
  // The notebook that lists the note asks for it again.
  expect(queryClient.getQueryState(['notes', 'its-notebook'])?.isInvalidated).toBe(true)
})

// The editor was empty then, and saving it replaced the note.
it('offers no editor for a note that could not be loaded', async () => {
  const note = stored[`/notes/${id}`]
  delete stored[`/notes/${id}`]
  show('note')
  expect(await screen.findByText('common.error: Not found')).toBeInTheDocument()
  expect(screen.queryByLabelText('content')).toBeNull()
  expect(screen.getByRole('button', { name: 'sources.saveNote' })).toBeDisabled()

  stored[`/notes/${id}`] = note
  fireEvent.click(screen.getByRole('button', { name: 'common.retry' }))
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Khởi đầu 500 mg'))
  expect(screen.getByRole('button', { name: 'sources.saveNote' })).toBeEnabled()
})

it('opens an insight', async () => {
  show('insight')
  expect(await screen.findByText('Chống chỉ định khi eGFR dưới 30')).toBeTruthy()
})

// The editor opened the text of five minutes ago, and saving it removed what somebody
// else had written since. An insight that was made again was shown as it had been.
it.each([
  { modal: 'note', path: `/notes/${id}`, shown: () => screen.queryByLabelText<HTMLTextAreaElement>('content')?.value },
  { modal: 'insight', path: `/insights/${id}`, shown: () => screen.queryByRole('dialog')?.querySelector('p')?.textContent },
])('opens the $modal as it is now', async ({ modal, path, shown }) => {
  const { goTo } = show(modal)
  await waitFor(() => expect(shown()).toBe(stored[path].content))
  goTo({})
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

  stored[path].content = 'Bản mới của đồng nghiệp'
  goTo({ modal, id })
  const seen = [shown()]
  await waitFor(() => expect(seen.push(shown()) && shown()).toBe('Bản mới của đồng nghiệp'))
  expect(seen).not.toContain('Khởi đầu 500 mg')
})

it('leaves alone what is being written', async () => {
  const { drawAgain } = show('note')
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Khởi đầu 500 mg'))
  fireEvent.change(screen.getByLabelText('content'), { target: { value: 'Khởi đầu 500 mg, tăng dần' } })

  drawAgain()
  expect(screen.getByLabelText('content')).toHaveValue('Khởi đầu 500 mg, tăng dần')

  stored[`/notes/${id}`].content = 'Bản mới của đồng nghiệp'
  await act(async () => {
    onlineManager.setOnline(false)
    onlineManager.setOnline(true)
    await new Promise((resolve) => setTimeout(resolve, 50))
  })
  expect(screen.getByLabelText('content')).toHaveValue('Khởi đầu 500 mg, tăng dần')
})

async function change(from: string, to: string) {
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue(from))
  fireEvent.change(screen.getByLabelText('content'), { target: { value: to } })
}
const save = () => fireEvent.click(screen.getByRole('button', { name: 'sources.saveNote' }))

/** The hook as another part of the page has it, for example the list of the notes with its own editor. */
const elsewhere = <T,>(queryClient: QueryClient, hook: () => T) => renderHook(hook, {
  wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>,
}).result

// It stayed until the page behind it was loaded, which can take a while, and what was typed by then was lost.
// Before that the old text came back in it, and a second click on Save stored that.
it.each(['sources.saveNote', 'common.cancel'])('closes at once after a click on %s, also when the page behind it is still loading', async (name) => {
  show('note')
  address.push.mockImplementationOnce(() => loadNextPage(new Promise(() => {})))
  await change('Khởi đầu 500 mg', 'Tối đa 2000 mg')
  given.length = 0
  fireEvent.click(screen.getByRole('button', { name }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(address.push).toHaveBeenCalledTimes(1)
  if (name === 'sources.saveNote') expect(given).not.toContain('Khởi đầu 500 mg')
})

// By Back after a link to a heading in its text, or by another click on it. Somebody else can have saved by then.
it('opens again, as the note is now, when that comes before the page behind it', async () => {
  show('note')
  address.push.mockImplementationOnce(() => loadNextPage(new Promise(() => {})))
  await change('Khởi đầu 500 mg', 'Tối đa 2000 mg')
  save()
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  Object.assign(stored[`/notes/${id}`], { content: 'Bản mới của đồng nghiệp', updated: now() })

  given.length = 0
  act(() => loadNextPage())
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Bản mới của đồng nghiệp'))
  expect(given).not.toContain('Tối đa 2000 mg')
  expect(screen.getByLabelText('content')).toBeEnabled()
  expect(screen.getByRole('button', { name: 'sources.saveNote' })).toBeEnabled()
})

// The text from before the save was in the editor, and saving it removed the new one.
// At once the answer of the save is still there. A moment later nothing is kept, and the note
// is loaded first: somebody else can have saved since.
it.each([
  { when: 'at once', wait: () => {}, beforeItIsLoaded: 'Tối đa 2000 mg' },
  { when: 'a moment later', wait: moment, beforeItIsLoaded: 'still loading' },
])('opens a note that was just saved as it was saved, $when', async ({ wait, beforeItIsLoaded }) => {
  const { goTo } = show('note')
  await change('Khởi đầu 500 mg', 'Tối đa 2000 mg')
  const load = hold('get')
  // Directly after the call of the router: the answer of the save is only kept until the next timer, and waitFor sets one.
  const isOpenAgain = new Promise<void>((resolve) => address.push.mockImplementationOnce(resolve)).then(async () => {
    goTo({})
    await wait()
    given.length = 0
    goTo({ modal: 'note', id })
  })
  save()
  await waitFor(() => isOpenAgain)
  await moment()
  expect(screen.queryByLabelText<HTMLTextAreaElement>('content')?.value ?? 'still loading').toBe(beforeItIsLoaded)
  load()
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Tối đa 2000 mg'))
  expect(given).not.toContain('Khởi đầu 500 mg')
})

// The server had read the text before the save, and it came after the answer of the save.
it('opens a note as it was saved while it was loading', async () => {
  const load = hold('get')
  const { queryClient } = show('note')
  await moment()
  const other = elsewhere(queryClient, useUpdateNote)
  await act(() => other.current.mutateAsync({ id, data: { content: 'Tối đa 2000 mg' } }))

  given.length = 0
  load()
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Tối đa 2000 mg'))
  expect(given).not.toContain('Khởi đầu 500 mg')
})

// The answer of a save is not kept for the next opening: somebody else can have saved since.
it('opens a note as it is now when the last save ended while it was not open', async () => {
  const { queryClient, goTo } = show()
  const other = elsewhere(queryClient, useUpdateNote)
  await act(() => other.current.mutateAsync({ id, data: { content: 'Tối đa 2000 mg' } }))
  Object.assign(stored[`/notes/${id}`], { content: 'Bản mới của đồng nghiệp', updated: now() })

  given.length = 0
  goTo({ modal: 'note', id })
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Bản mới của đồng nghiệp'))
  expect(given).not.toContain('Tối đa 2000 mg')
})

// The answer of a save can be late, and somebody else can have saved before it came.
it('keeps the newer text when an older save is answered', async () => {
  const { queryClient, goTo } = show()
  const answer = hold('put')
  const other = elsewhere(queryClient, useUpdateNote)
  act(() => other.current.mutate({ id, data: { content: 'Tối đa 2000 mg' } }))
  await waitFor(() => expect(stored[`/notes/${id}`].content).toBe('Tối đa 2000 mg'))
  Object.assign(stored[`/notes/${id}`], { content: 'Bản mới của đồng nghiệp', updated: now() })

  given.length = 0
  goTo({ modal: 'note', id })
  await waitFor(() => expect(screen.getByLabelText('content')).toHaveValue('Bản mới của đồng nghiệp'))
  answer()
  await waitFor(() => expect(queryClient.isMutating()).toBe(0))
  await moment()
  expect(screen.getByLabelText('content')).toHaveValue('Bản mới của đồng nghiệp')
  expect(given).not.toContain('Tối đa 2000 mg')
})

// The window that was open by then closed, and the page came back on which the save was started.
it.each<[string, Record<string, string>]>([
  ['another page', {}],
  ['another note', { modal: 'note', id: 'another' }],
  ['an insight', { modal: 'insight', id }],
])('leaves somebody alone who has gone on to %s while a note is saved', async (_, params) => {
  stored['/notes/another'] = { id: 'another', title: 'Theo dõi', content: 'Tái khám sau 2 tuần', updated: now() }
  const { queryClient, goTo } = show('note')
  await change('Khởi đầu 500 mg', 'Tối đa 2000 mg')
  const answer = hold('put')
  save()
  await waitFor(() => expect(stored[`/notes/${id}`].content).toBe('Tối đa 2000 mg'))
  goTo(params)
  answer()
  await waitFor(() => expect(queryClient.isMutating()).toBe(0))
  await moment()
  expect(address.push).not.toHaveBeenCalled()
})

// The note was loaded again with the list, and what a colleague had saved replaced the text.
it('leaves alone what is being written when another note is deleted', async () => {
  const { queryClient } = show('note')
  await change('Khởi đầu 500 mg', 'Khởi đầu 500 mg, tăng dần')
  stored[`/notes/${id}`].content = 'Bản mới của đồng nghiệp'
  stored['/notes/another'] = {}
  const other = elsewhere(queryClient, useDeleteNote)
  await act(() => other.current.mutateAsync('another'))
  await moment()
  expect(screen.getByLabelText('content')).toHaveValue('Khởi đầu 500 mg, tăng dần')
})
