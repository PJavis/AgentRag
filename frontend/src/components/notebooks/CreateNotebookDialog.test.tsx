import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { AxiosError } from 'axios'
import { useState } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import { CreateNotebookDialog } from './CreateNotebookDialog'

const router = vi.hoisted(() => ({ push: vi.fn() })) // one object, as in the app
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))

function Page() {
  const [open, setOpen] = useState(false)
  return (
    <>
      <button onClick={() => setOpen(true)}>open</button>
      <CreateNotebookDialog open={open} onOpenChange={setOpen} />
    </>
  )
}

/** What the server was asked to create. It answers when `answer` is called. */
let asked: { name: string; description: string }[]
let answer: (how?: 'refused' | 'empty') => Promise<void>
let client: QueryClient
let leave: () => void

beforeEach(() => {
  router.push.mockClear()
  asked = []
  apiClient.defaults.adapter = (config) => new Promise((resolve, reject) => {
    const data = JSON.parse(config.data)
    asked.push(data)
    answer = async (how) => {
      if (how === 'refused') reject(new AxiosError('Network Error', 'ERR_NETWORK', config))
      else resolve({ status: 200, statusText: '', headers: {}, config, data: how === 'empty' ? '' : { ...data, id: `id-of-${data.name}` } })
      await waitFor(() => expect(client.isMutating()).toBe(0))
      await act(() => new Promise((done) => setTimeout(done, 20)))
    }
  })
  client = new QueryClient()
  leave = render(<QueryClientProvider client={client}><Page /></QueryClientProvider>).unmount
})

const name = () => screen.getByLabelText(/^common.name/)
const description = () => screen.getByLabelText('common.description')
const create = () => screen.getByRole('button', { name: /notebooks.createNew|common.creating/ })
const cancel = () => screen.getByRole('button', { name: 'common.cancel' })
const isClosed = () => waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

async function write(called: string) {
  fireEvent.click(screen.getByText('open'))
  fireEvent.change(name(), { target: { value: called } })
  await waitFor(() => expect(create()).toBeEnabled())
}

async function send(called: string) {
  await write(called)
  fireEvent.click(create())
  await waitFor(() => expect(asked).toContainEqual(expect.objectContaining({ name: called })))
}

it('goes to the new notebook, and is empty the next time', async () => {
  await send('First')
  await answer()
  await isClosed()
  expect(router.push.mock.calls).toEqual([['/notebooks/id-of-First']])

  fireEvent.click(screen.getByText('open'))
  expect(name()).toHaveValue('')
  expect(create()).toBeDisabled()
})

// A proxy can answer in place of the server.
it('goes nowhere when there is no notebook in the answer', async () => {
  await send('First')
  await answer('empty')
  await isClosed()
  expect(router.push).not.toHaveBeenCalled()
})

// It went to the new notebook, and what was being written by then on another page was lost.
it.each([
  { how: 'closed with Cancel', go: () => fireEvent.click(cancel()) },
  { how: 'closed with Escape', go: () => fireEvent.keyDown(name(), { key: 'Escape' }) },
  { how: 'gone with its page', go: () => leave() },
])('goes nowhere when it is $how before the notebook is created', async ({ go }) => {
  const invalidated = vi.spyOn(client, 'invalidateQueries')
  await send('First')
  go()
  await answer()
  expect(router.push).not.toHaveBeenCalled()
  // The notebook is there all the same.
  expect(invalidated).toHaveBeenCalledWith({ queryKey: ['notebooks'] })
})

// Create was off until then. Then the window closed again, and what was typed in it was lost.
it('stays open for the next notebook when the one before is created', async () => {
  await send('First')
  fireEvent.click(cancel())
  await write('Second')
  await answer()
  expect(name()).toHaveValue('Second')
  expect(router.push).not.toHaveBeenCalled()

  fireEvent.click(create())
  await waitFor(() => expect(asked).toHaveLength(2))
  await answer()
  await isClosed()
  expect(router.push.mock.calls).toEqual([['/notebooks/id-of-Second']])
})

// What was typed meanwhile was not in the new notebook.
it('cannot be written in while the notebook is being created, but again when that failed', async () => {
  await send('First')
  await waitFor(() => expect(create()).toBeDisabled())
  expect(name()).toHaveAttribute('readonly')
  expect(description()).toHaveAttribute('readonly')
  expect(cancel()).toBeEnabled()

  await answer('refused')
  expect(name()).toHaveValue('First')
  expect(name()).not.toHaveAttribute('readonly')
  expect(description()).not.toHaveAttribute('readonly')
  expect(create()).toBeEnabled()
  expect(router.push).not.toHaveBeenCalled()
})

// If it is on for a moment when the window closes, a double click that ends then sends the empty form, and the next window
// begins with the error of that.
it('keeps Create off from the click until the window is gone', async () => {
  await send('First')
  await waitFor(() => expect(create()).toBeDisabled())
  const switched = vi.fn()
  new MutationObserver(switched).observe(create(), { attributeFilter: ['disabled'] })
  await answer()
  await isClosed()
  expect(switched).not.toHaveBeenCalled()
})

// The button got narrower, and Cancel moved to where Create had been pressed: a double click closed the window.
// So did a double tap near its edge: while the button was off, it let the tap through, and the browser gave it to Cancel.
it('has both labels in its button all the time, and shows one', async () => {
  const shown = () => ['notebooks.createNew', 'common.creating'].filter((label) => !within(create()).getByText(label).matches('.invisible'))
  await write('First')
  expect(shown()).toEqual(['notebooks.createNew'])

  fireEvent.click(create())
  await waitFor(() => expect(create()).toBeDisabled())
  expect(shown()).toEqual(['common.creating'])
  expect(create()).not.toHaveClass('disabled:pointer-events-none')
})
