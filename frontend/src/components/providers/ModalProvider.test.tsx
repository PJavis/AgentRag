import { onlineManager, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { AxiosError } from 'axios'
import { beforeEach, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import { ModalProvider } from './ModalProvider'

const address = vi.hoisted(() => ({ params: new URLSearchParams(), push: vi.fn() }))
vi.mock('next/navigation', () => ({
  useRouter: () => address, usePathname: () => '/search', useSearchParams: () => address.params,
}))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.mock('@/components/ui/markdown-editor', () => ({
  MarkdownEditor: ({ value, onChange }: { value: string; onChange: (value: string) => void }) =>
    <textarea aria-label="content" value={value} onChange={(e) => onChange(e.target.value)} />,
}))

const id = '8281001d-fb57-4a78-bbe1-a35f5763f718'
let stored: Record<string, Record<string, string>>

// Like the server, which finds a note or an insight by its id and by nothing else
beforeEach(() => {
  stored = {
    [`/notes/${id}`]: { id, title: 'Liều metformin', content: 'Khởi đầu 500 mg' },
    [`/insights/${id}`]: { id, insight_type: 'Tóm tắt', content: 'Chống chỉ định khi eGFR dưới 30' },
  }
  apiClient.defaults.adapter = async (config) => {
    const row = stored[config.url!]
    const answer = { status: row ? 200 : 404, statusText: '', headers: {}, config, data: row ?? { detail: 'Not found' } }
    if (!row) throw new AxiosError('Request failed', undefined, config, null, answer)
    if (config.method === 'put') Object.assign(row, JSON.parse(config.data))
    return { ...answer, data: { ...row } }
  }
})

function show(modal: string) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const page = () => <QueryClientProvider client={queryClient}><ModalProvider /></QueryClientProvider>
  address.params = new URLSearchParams({ modal, id })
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
