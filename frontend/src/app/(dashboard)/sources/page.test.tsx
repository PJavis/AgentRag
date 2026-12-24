import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode, type ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { useCreateSource } from '@/lib/hooks/use-sources'
import SourcesPage from './page'

const { list, remove, create, router, error } = vi.hoisted(() => ({
  list: vi.fn(), remove: vi.fn(), create: vi.fn(), router: { push: vi.fn() }, error: vi.fn(),
}))
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/components/layout/AppShell', () => ({ AppShell: ({ children }: { children: ReactNode }) => children }))
vi.mock('@/lib/api/sources', () => ({ sourcesApi: { list, create, delete: remove } }))
vi.mock('sonner', () => ({ toast: { error, success: vi.fn() } }))

let stored: { id: string, title: string, created: string }[]
let height = 0
Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { configurable: true, get: () => height })

beforeEach(() => {
  height = 10_000 // the end of the list is out of sight, so nothing loads by itself
  stored = Array.from({ length: 40 }, (_, i) => ({ id: `d${i}`, title: `Tài liệu ${i}`, created: '2026-01-01' }))
  list.mockImplementation(async ({ limit, offset }) => stored.slice(offset, offset + limit))
  remove.mockReset().mockImplementation(async (id) => { stored = stored.filter((s) => s.id !== id) })
  router.push.mockClear()
  error.mockClear()
})

const titles = () => screen.queryAllByText(/^Tài liệu \d+$/).map((e) => e.textContent)
function Upload() {
  const { mutate } = useCreateSource()
  return <button onClick={() => mutate({ type: 'upload', notebooks: [] })}>upload</button>
}
// As in development, where React renders and starts everything twice.
const show = async (rows = 30) => {
  render(<StrictMode><QueryClientProvider client={new QueryClient()}><Upload /><SourcesPage /></QueryClientProvider></StrictMode>)
  await waitFor(() => expect(titles()).toHaveLength(rows))
}
const askToDelete = (row: number) => {
  fireEvent.click(within(screen.getAllByRole('row')[row + 1]).getByRole('button'))
  return screen.getByRole('button', { name: 'common.delete' })
}

it('finds a document that has not been scrolled to', async () => {
  await show()
  const box = screen.getByRole('textbox')
  box.focus()
  fireEvent.change(box, { target: { value: 'liệu 39' } })
  await waitFor(() => expect(titles()).toEqual(['Tài liệu 39']))
  expect(box).toHaveFocus()
})

it('shows all documents when there is room for them, and each one once', async () => {
  height = 0
  await show(40)
  fireEvent.click(screen.getByRole('button', { name: /created/i }))
  await waitFor(() => expect(list.mock.lastCall![0]).toMatchObject({ sort_by: 'created', offset: 30 }))
  await waitFor(() => expect(titles()).toEqual(stored.map((s) => s.title)))
})

it('shows a document that was just uploaded', async () => {
  await show()
  create.mockImplementation(async () => { stored.unshift({ id: 'new', title: 'Tài liệu 99', created: '2026-01-02' }) })
  fireEvent.click(screen.getByText('upload'))
  await waitFor(() => expect(titles()[0]).toBe('Tài liệu 99'))
})

it('misses no document on the next page after a delete', async () => {
  await show()
  fireEvent.click(askToDelete(0))
  await waitFor(() => expect(titles()[0]).toBe('Tài liệu 1'))
  height = 0
  fireEvent.scroll(screen.getByRole('table').parentElement!)
  await waitFor(() => expect(titles()).toEqual(stored.map((s) => s.title)))
})

it('leaves Enter to the button that has the focus', async () => {
  await show()
  const confirm = askToDelete(0)
  expect(fireEvent.keyDown(confirm, { key: 'Enter' })).toBe(true) // not prevented
  expect(router.push).not.toHaveBeenCalled()
})

it('opens the chosen document with the keys, from the list and from the search box', async () => {
  await show()
  fireEvent.keyDown(screen.getByRole('table'), { key: 'ArrowDown' })
  fireEvent.keyDown(screen.getByRole('table'), { key: 'Enter' })
  expect(router.push).toHaveBeenLastCalledWith('/sources/d1')
  const box = screen.getByRole('textbox')
  expect(fireEvent.keyDown(box, { key: 'Home' })).toBe(true) // moves the cursor in the text
  fireEvent.keyDown(box, { key: 'ArrowDown' })
  fireEvent.keyDown(box, { key: 'Enter' })
  expect(router.push).toHaveBeenLastCalledWith('/sources/d2')
})

it('says how many documents were not deleted, and why', async () => {
  await show()
  remove.mockImplementation(async (id) => {
    if (id !== 'd0') throw Object.assign(new Error(), { detail: 'Still in use' })
  })
  fireEvent.click(screen.getAllByRole('checkbox')[1])
  fireEvent.click(screen.getAllByRole('checkbox')[2])
  fireEvent.click(screen.getByRole('button', { name: 'common.delete (2)' }))
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'common.delete' })))
  expect(error.mock.calls).toEqual([['sources.failedToDeleteSource (1/2)', { description: 'Still in use' }]])
  expect(screen.getByRole('button', { name: 'common.delete (1)' })).toBeInTheDocument() // the refused one, for another try
})
