import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, configure, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode, type ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { useCreateSource } from '@/lib/hooks/use-sources'
import SourcesPage from './page'

const { list, remove, create, router, error, success } = vi.hoisted(() => ({
  list: vi.fn(), remove: vi.fn(), create: vi.fn(), router: { push: vi.fn() }, error: vi.fn(), success: vi.fn(),
}))
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/components/layout/AppShell', () => ({ AppShell: ({ children }: { children: ReactNode }) => children }))
vi.mock('@/lib/api/sources', () => ({ sourcesApi: { list, create, delete: remove } }))
vi.mock('sonner', () => ({ toast: { error, success } }))

let stored: { id: string, title: string, created: string }[]
let height = 0
// A page of 100 rows is a lot for jsdom, and to tell which of them are hidden even more.
configure({ defaultHidden: true, asyncUtilTimeout: 10_000 })
vi.setConfig({ testTimeout: 60_000 })
Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { configurable: true, get: () => height })

beforeEach(() => {
  height = 10_000 // the end of the list is out of sight, so nothing loads by itself
  stored = Array.from({ length: 140 }, (_, i) => ({ id: `d${i}`, title: `Tài liệu ${i}`, created: '2026-01-01' }))
  list.mockImplementation(async ({ limit, offset }) => stored.slice(offset, offset + limit))
  remove.mockReset().mockImplementation(async (id) => { stored = stored.filter((s) => s.id !== id) })
  router.push.mockClear()
  error.mockClear()
  success.mockClear()
})

const titles = () => screen.queryAllByText(/^Tài liệu \d+$/).map((e) => e.textContent)
function Upload() {
  const { mutate } = useCreateSource()
  return <button onClick={() => mutate({ type: 'upload', notebooks: [] })}>upload</button>
}
// As in development, where React renders and starts everything twice.
const show = async (rows = 100) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<StrictMode><QueryClientProvider client={client}><Upload /><SourcesPage /></QueryClientProvider></StrictMode>)
  await waitFor(() => expect(titles()).toHaveLength(rows))
}
const search = (text: string) => fireEvent.change(screen.getByRole('textbox'), { target: { value: text } })
/** From now on the list takes a moment to arrive. */
const slowList = () => list.mockImplementation(({ limit, offset }) => {
  const rows = stored.slice(offset, offset + limit)
  return new Promise((resolve) => setTimeout(() => resolve(rows), 50))
})
const askToDelete = (row: number) => {
  fireEvent.click(within(screen.getAllByRole('row')[row + 1]).getByRole('button'))
  return screen.getByRole('button', { name: 'common.delete' })
}

it('finds a document that has not been scrolled to', async () => {
  await show()
  const box = screen.getByRole('textbox')
  box.focus()
  search('liệu 139')
  await waitFor(() => expect(titles()).toEqual(['Tài liệu 139']))
  expect(box).toHaveFocus()
})

it('shows all documents when there is room for them, and each one once', async () => {
  height = 0
  await show(140)
  fireEvent.click(screen.getByRole('button', { name: /created/i }))
  await waitFor(() => expect(list.mock.lastCall![0]).toMatchObject({ sort_by: 'created', offset: 100 }))
  await waitFor(() => expect(titles()).toEqual(stored.map((s) => s.title)))
})

it('says which documents failed, and why, instead of whether they were indexed', async () => {
  Object.assign(stored[0], { embedded: true })
  Object.assign(stored[1], { embedded: true, status: 'failed', message: 'Not completely deleted' })
  await show()
  const [, indexed, failed] = screen.getAllByRole('row')
  expect(within(indexed).getByText('sources.yes')).toBeInTheDocument()
  expect(within(failed).queryByText('sources.yes')).toBeNull()
  expect(within(failed).getByText('sources.statusFailed')).toHaveAttribute('title', 'Not completely deleted')
})

it('shows a document that was just uploaded', async () => {
  await show()
  create.mockImplementation(async () => {
    stored.unshift({ id: 'new', title: 'Tài liệu 999', created: '2026-01-02' })
    return stored[0]
  })
  fireEvent.click(screen.getByText('upload'))
  await waitFor(() => expect(titles()[0]).toBe('Tài liệu 999'))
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

it('does not keep a document that was deleted while more of them were loaded', async () => {
  await show()
  slowList()
  search('Tài liệu') // asks for the next page
  fireEvent.click(askToDelete(0))
  await waitFor(() => expect(titles()).toEqual(stored.map((s) => s.title)))
  expect(titles()).toHaveLength(139)
})

it('says when a further page cannot be loaded, and tries again', async () => {
  await show()
  list.mockRejectedValue(new Error())
  search('liệu 139')
  await screen.findByText('sources.failedToLoad')
  const asked = list.mock.calls.length
  await act(() => new Promise((resolve) => setTimeout(resolve, 50)))
  expect(list).toHaveBeenCalledTimes(asked) // not over and over

  fireEvent.click(screen.getByRole('button', { name: 'common.retry' }))
  await waitFor(() => expect(list).toHaveBeenCalledTimes(asked + 1))
  await screen.findByText('sources.failedToLoad')

  slowList()
  search('liệu 138')
  await waitFor(() => expect(titles()).toEqual(['Tài liệu 138']))
  expect(screen.queryByText('sources.failedToLoad')).toBeNull()
})

it('does not wait for the list to tell of a delete, and leaves the dialog for the next one open', async () => {
  await show()
  slowList()
  let deleted!: () => void
  remove.mockImplementationOnce((id) => new Promise<void>((resolve) => {
    deleted = () => { stored = stored.filter((s) => s.id !== id); resolve() }
  }))
  fireEvent.click(askToDelete(0))
  askToDelete(1)
  await act(async () => deleted())
  expect(success).toHaveBeenCalledWith('sources.sourceDeletedSuccess')
  expect(titles()[0]).toBe('Tài liệu 0')
  await waitFor(() => expect(titles()[0]).toBe('Tài liệu 1'))
  expect(screen.getByRole('alertdialog')).toBeInTheDocument()
})

it('does not ask again to delete what is being deleted', async () => {
  await show()
  let deleted!: () => void
  remove.mockImplementation(() => new Promise<void>((resolve) => { deleted = resolve }))
  fireEvent.click(screen.getAllByRole('checkbox')[1])
  const ticked = screen.getByRole('button', { name: 'common.delete (1)' })
  fireEvent.click(ticked)
  fireEvent.click(screen.getByRole('button', { name: 'common.delete' }))
  expect(ticked).toBeDisabled()
  await act(async () => deleted())
  expect(screen.queryByRole('button', { name: /common.delete/ })).toBeNull()
})

it('finds a title whose accents are letters of their own, as a Mac writes them', async () => {
  stored[3].title = 'Phác đồ'.normalize('NFD')
  await show(99)
  search('phác đồ')
  await waitFor(() => expect(screen.getAllByRole('row')).toHaveLength(2)) // one of them is the head
})
