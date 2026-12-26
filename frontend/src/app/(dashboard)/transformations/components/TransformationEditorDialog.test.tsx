import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { AxiosError } from 'axios'
import { beforeEach, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import { Transformation } from '@/lib/types/transformations'
import { TransformationEditorDialog } from './TransformationEditorDialog'

vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.mock('@/components/ui/markdown-editor', () => ({
  MarkdownEditor: ({ value, onChange }: { value: string; onChange: (value: string) => void }) =>
    <textarea aria-label="prompt" value={value} onChange={(e) => onChange(e.target.value)} />,
}))

let stored: Transformation
let isBroken: boolean

beforeEach(() => {
  isBroken = false
  stored = { id: 't', name: 'tom-tat', title: 'Tóm tắt', description: 'Ngắn gọn', prompt: 'Tóm tắt trong 5 ý' } as Transformation
  apiClient.defaults.adapter = async (config) => {
    if (isBroken) throw new AxiosError('Network Error', 'ERR_NETWORK', config)
    if (config.method === 'put') stored = { id: stored.id, ...JSON.parse(config.data) }
    return { status: 200, statusText: '', headers: {}, config, data: { ...stored } }
  }
})

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 5 * 60 * 1000 } } })
  const listed = { ...stored }, close = vi.fn()
  const page = (open: boolean) =>
    <QueryClientProvider client={client}>
      <TransformationEditorDialog open={open} onOpenChange={close} transformation={open ? listed : undefined} />
    </QueryClientProvider>
  const { rerender } = render(page(true))
  return { set: (open: boolean) => rerender(page(open)), close }
}

// Saving the text of five minutes ago removed what somebody else had changed since.
it('opens a transformation as it is now', async () => {
  const { set } = show()
  await waitFor(() => expect(screen.getByLabelText('prompt')).toHaveValue('Tóm tắt trong 5 ý'))
  set(false)
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  stored.prompt = 'Tóm tắt trong 3 ý'
  set(true)
  await waitFor(() => expect(screen.getByLabelText('prompt')).toHaveValue('Tóm tắt trong 3 ý'))
})

// It showed the text of the list, which could be from before the last save, and saving that removed the new one.
it('offers no editor for a transformation that could not be loaded', async () => {
  isBroken = true
  show()
  expect(await screen.findByText(/^common.error: /)).toBeInTheDocument()
  expect(screen.queryByLabelText('prompt')).toBeNull()
  expect(screen.getByRole('button', { name: 'common.editTransformation' })).toBeDisabled()

  isBroken = false
  fireEvent.click(screen.getByRole('button', { name: 'common.retry' }))
  await waitFor(() => expect(screen.getByLabelText('prompt')).toHaveValue('Tóm tắt trong 5 ý'))
  expect(screen.getByRole('button', { name: 'common.editTransformation' })).toBeEnabled()
})

it('saves that the description was removed', async () => {
  show()
  await waitFor(() => expect(screen.getByLabelText('notebooks.addDescription')).toHaveValue('Ngắn gọn'))
  fireEvent.change(screen.getByLabelText('notebooks.addDescription'), { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: 'common.editTransformation' }))
  await waitFor(() => expect(stored).toEqual({ id: 't', name: 'tom-tat', title: 'Tóm tắt', description: '', prompt: 'Tóm tắt trong 5 ý' }))
})

// Enter in the name or title saves too. A field that is disabled then loses the focus: Shift+Tab leads to the page
// behind the window, and what is typed after a save that failed goes nowhere.
it.each(['transformations.name', 'common.title', 'notebooks.addDescription'])('leaves the focus in %s while it is saved', async (label) => {
  show()
  const field = await screen.findByLabelText<HTMLInputElement>(label)
  field.focus()
  let refuse = () => {}
  apiClient.defaults.adapter = (config) => new Promise((_, reject) => {
    refuse = () => reject(new AxiosError('Network Error', 'ERR_NETWORK', config))
  })
  fireEvent.submit(field.form!)
  await waitFor(() => expect(screen.getByLabelText('prompt')).toBeDisabled())
  expect(field.readOnly).toBe(true)
  // jsdom takes the focus from a disabled field only a moment later.
  expect(field).toBeEnabled()
  expect(field).toHaveFocus()

  refuse()
  await waitFor(() => expect(screen.getByLabelText('prompt')).toBeEnabled())
  expect(field.readOnly).toBe(false)
  expect(field).toHaveFocus()
})

it('does not lose a text by Escape', async () => {
  const close = show().close
  await waitFor(() => expect(screen.getByLabelText('prompt')).toHaveValue('Tóm tắt trong 5 ý'))
  fireEvent.change(screen.getByLabelText('prompt'), { target: { value: 'Tóm tắt trong 3 ý' } })
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  expect(screen.getByLabelText('prompt')).toHaveValue('Tóm tắt trong 3 ý')
  expect(close).not.toHaveBeenCalled()

  fireEvent.change(screen.getByLabelText('prompt'), { target: { value: 'Tóm tắt trong 5 ý' } })
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  expect(close).toHaveBeenCalledWith(false)
})
