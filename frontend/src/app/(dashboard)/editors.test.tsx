import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { AxiosError, type AxiosAdapter } from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import { useDeleteNote, useNotes } from '@/lib/hooks/use-notes'
import { useDeleteTransformation, useTransformations } from '@/lib/hooks/use-transformations'
import { NotesColumn } from './notebooks/components/NotesColumn'
import { TransformationsList } from './transformations/components/TransformationsList'

/** Every text that the editor was given, even if only for a moment. */
const given = vi.hoisted(() => [] as string[])
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.mock('@/components/ui/markdown-editor', () => ({
  MarkdownEditor: ({ value, onChange }: { value: string; onChange: (value: string) => void }) => {
    given.push(value)
    return <textarea aria-label="text" value={value} onChange={(e) => onChange(e.target.value)} />
  },
}))

function Notes() {
  const { data, isLoading } = useNotes('n')
  return <NotesColumn notes={data} isLoading={isLoading} notebookId="n" />
}

function Transformations() {
  const { data, isLoading } = useTransformations()
  return <TransformationsList transformations={data} isLoading={isLoading} />
}

let stored: Record<string, Record<string, string>>
let clock = 0
const now = () => new Date(++clock).toISOString()

beforeEach(() => {
  stored = {}
  for (const id of ['a', 'b']) {
    const row = { id, title: `Title ${id}`, created: now(), updated: now() }
    stored[`/notes/${id}`] = { ...row, content: `Old ${id}` }
    stored[`/transformations/${id}`] = { ...row, name: `Name ${id}`, prompt: `Old ${id}` }
  }
  apiClient.defaults.adapter = async (config) => {
    const ok = { status: 200, statusText: '', headers: {}, config }
    const [, list, id = String(++clock)] = config.url!.split('/')
    const url = `/${list}/${id}`
    if (config.method === 'get' && url !== config.url) {
      return { ...ok, data: Object.keys(stored).filter((key) => key.startsWith(config.url!)).map((key) => ({ ...stored[key] })) }
    }
    if (config.method === 'delete') delete stored[url]
    if (config.data) stored[url] = { ...stored[url], id, ...JSON.parse(config.data), updated: now() }
    return { ...ok, data: { ...stored[url] } }
  }
})

/** Holds back requests with this method until the returned function is called, which can also refuse them. */
function hold(method: string) {
  const server = apiClient.defaults.adapter as AxiosAdapter
  let answer: (how?: 'refused') => void = () => {}
  const held = new Promise<unknown>((resolve) => { answer = resolve })
  apiClient.defaults.adapter = async (config) => {
    if (config.method === method && await held === 'refused') throw new AxiosError('Network Error', 'ERR_NETWORK', config)
    return server(config)
  }
  return answer
}

const moment = () => act(() => new Promise((resolve) => setTimeout(resolve, 20)))
const button = (name: string | RegExp) => screen.getByRole('button', { name })
const press = (name: string) => fireEvent.click(button(name))
const text = () => screen.getByLabelText('text')
const write = (value: string) => fireEvent.change(text(), { target: { value } })
const isLocked = (field: HTMLElement) => field.matches(':disabled, [readonly]')

describe.each([
  {
    what: 'note', url: '/notes', field: 'content', page: <Notes />, useDelete: useDeleteNote,
    open: (id: string) => fireEvent.click(screen.getByText(`Title ${id}`)),
    title: () => within(screen.getByRole('dialog')).getAllByRole('button')[0],
    save: 'sources.saveNote', add: 'common.writeNote', create: 'sources.createNoteBtn', fill: () => {},
  },
  {
    what: 'transformation', url: '/transformations', field: 'prompt', page: <Transformations />, useDelete: useDeleteTransformation,
    open: (id: string) => fireEvent.click(screen.getAllByRole('button', { name: 'common.edit', hidden: true })['ab'.indexOf(id)]),
    title: () => screen.getByLabelText('common.title'),
    save: 'common.editTransformation', add: 'transformations.createNew', create: 'transformations.createNew',
    fill: () => ['transformations.name', 'common.title'].forEach((label) =>
      fireEvent.change(screen.getByLabelText(label), { target: { value: 'New' } })),
  },
])('the editor of a $what', ({ what, url, field, page, useDelete, open, title, save, add, create, fill }) => {
  let client: QueryClient
  const storedText = (id: string) => stored[`${url}/${id}`][field]
  const allTexts = () => Object.values(stored).map((row) => row[field])
  const isSaving = () => waitFor(() => expect(client.isMutating()).toBe(1))
  const isSaved = async () => {
    await waitFor(() => expect(client.isMutating()).toBe(0))
    await moment()
  }
  const isClosed = () => waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  const change = async (id: string, to: string) => {
    open(id)
    await waitFor(() => expect(text()).toHaveValue(storedText(id)))
    write(to)
  }
  const writeNew = (value: string) => {
    press(add)
    fill()
    write(value)
  }

  beforeEach(async () => {
    client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}>{page}</QueryClientProvider>)
    await screen.findAllByText(/ a$/)
  })

  // It showed the text from before the save, and saving that removed the new one.
  it('shows what was saved when it is opened again', async () => {
    await change('a', 'New a')
    const load = hold('get')
    given.length = 0
    press(save)
    await isClosed()
    open('a')
    await moment()
    load()
    await waitFor(() => expect(text()).toHaveValue('New a'))
    expect(given).not.toContain('Old a')
    // The list has it too.
    const [[, list]] = client.getQueriesData({ queryKey: [`${what}s`] })
    expect(list).toContainEqual(expect.objectContaining({ [field]: 'New a' }))
  })

  // It was loaded again with the list, and what a colleague had saved replaced the text.
  it('leaves alone what is being written when another one is deleted', async () => {
    await change('a', 'New a')
    stored[`${url}/a`][field] = 'By a colleague'
    const other = renderHook(useDelete, {
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    }).result
    await act(() => other.current.mutateAsync('b'))
    await waitFor(() => expect(screen.queryByText(/ b$/)).toBeNull())
    expect(text()).toHaveValue('New a')
  })

  // The window closed by itself when the one before was saved, and the text in it was gone.
  it.each([
    { sent: 'saved', first: 'closed' }, { sent: 'saved', first: 'left open' },
    { sent: 'created', first: 'closed' }, { sent: 'created', first: 'left open' },
  ])('stays open for the next one when the one before, $first, is $sent', async ({ sent, first }) => {
    const answer = hold(sent === 'saved' ? 'put' : 'post')
    if (sent === 'saved') await change('a', 'First')
    else writeNew('First')
    press(sent === 'saved' ? save : create)
    await isSaving()
    if (first === 'closed') press('common.cancel')
    await change('b', 'New b')
    expect(button(save)).toBeEnabled()

    answer()
    await isSaved()
    expect(allTexts()).toContain('First')
    expect(text()).toHaveValue('New b')
    press(save)
    await isClosed()
    expect(storedText('b')).toBe('New b')
  })

  it('stays open for the next new one when the one before is created', async () => {
    const answer = hold('post')
    writeNew('First')
    press(create)
    await isSaving()
    press('common.cancel')
    writeNew('Second')
    expect(button(create)).toBeEnabled()

    answer()
    await isSaved()
    expect(allTexts()).toContain('First')
    expect(text()).toHaveValue('Second')
    press(create)
    await isClosed()
    expect(allTexts()).toContain('Second')
  })

  // What was written meanwhile was gone when the save ended.
  it.each(['saved', 'created'])('cannot be written in while it is %s, but again when that failed', async (how) => {
    const answer = hold(how === 'saved' ? 'put' : 'post')
    if (how === 'saved') await change('a', 'New')
    else writeNew('New')
    press(how === 'saved' ? save : create)
    await waitFor(() => expect(text()).toBeDisabled())
    expect(isLocked(title())).toBe(true)
    expect(button(/^common.(saving|creating)/)).toBeDisabled()
    expect(button('common.cancel')).toBeEnabled()

    answer('refused')
    await waitFor(() => expect(text()).toBeEnabled())
    expect(isLocked(title())).toBe(false)
    expect(button(how === 'saved' ? save : create)).toBeEnabled()
    expect(text()).toHaveValue('New')
  })

  it('cannot be written in either when it is opened again meanwhile', async () => {
    await change('a', 'New a')
    const answer = hold('put')
    press(save)
    await isSaving()
    press('common.cancel')
    open('a')
    await waitFor(() => expect(text()).toHaveValue('Old a'))
    expect(text()).toBeDisabled()

    answer()
    await isSaved()
    expect(text()).toHaveValue('New a')
    expect(text()).toBeEnabled()
  })
})
