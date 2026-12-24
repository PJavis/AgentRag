import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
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
  address.params = new URLSearchParams({ modal, id })
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={queryClient}><ModalProvider /></QueryClientProvider>)
  return queryClient
}

// Its editor was empty, and saving a note failed everywhere.
it('opens a note from the search page and saves it', async () => {
  const queryClient = show('note')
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

it('opens an insight', async () => {
  show('insight')
  expect(await screen.findByText('Chống chỉ định khi eGFR dưới 30')).toBeTruthy()
})
