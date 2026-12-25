import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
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

beforeEach(() => {
  stored = { id: 't', name: 'tom-tat', title: 'Tóm tắt', description: 'Ngắn gọn', prompt: 'Tóm tắt trong 5 ý' } as Transformation
  apiClient.defaults.adapter = async (config) => {
    if (config.method === 'put') Object.assign(stored, JSON.parse(config.data))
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

it('saves that the description was removed', async () => {
  show()
  await waitFor(() => expect(screen.getByLabelText('notebooks.addDescription')).toHaveValue('Ngắn gọn'))
  fireEvent.change(screen.getByLabelText('notebooks.addDescription'), { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: 'common.editTransformation' }))
  await waitFor(() => expect(stored.description).toBe(''))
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
