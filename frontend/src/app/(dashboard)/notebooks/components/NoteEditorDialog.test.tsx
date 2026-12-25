import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import { NoteEditorDialog } from './NoteEditorDialog'

vi.mock('@/components/ui/markdown-editor', () => ({
  MarkdownEditor: ({ value, onChange }: { value: string; onChange: (value: string) => void }) =>
    <textarea aria-label="content" value={value} onChange={(e) => onChange(e.target.value)} />,
}))

const close = vi.fn()
beforeEach(() => {
  close.mockClear()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <NoteEditorDialog open onOpenChange={close} notebookId="n" />
    </QueryClientProvider>)
})

const content = () => screen.getByLabelText('content')
const escape = () => fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
/** The browser takes the focus away after "pointerdown". */
const clickBeside = async () => {
  await new Promise((r) => setTimeout(r)) // the dialog listens from the next moment on
  fireEvent.pointerDown(document.body)
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
  fireEvent.click(document.body)
}
const typeTitle = (text: string) => {
  fireEvent.click(screen.getByText('sources.untitledNote'))
  fireEvent.change(screen.getByPlaceholderText('sources.addTitle'), { target: { value: text } })
}

it.each([['Escape', escape], ['a click beside it', clickBeside]])('closes on %s while nothing is written', async (_, leave) => {
  await leave()
  expect(close).toHaveBeenCalledWith(false)
})

it.each([['Escape', escape], ['a click beside it', clickBeside]])('keeps a text that is not saved on %s', async (_, leave) => {
  fireEvent.change(content(), { target: { value: 'Metformin 500 mg' } })
  await leave()
  expect(content()).toHaveValue('Metformin 500 mg')
  expect(close).not.toHaveBeenCalled()

  fireEvent.click(screen.getByRole('button', { name: 'common.cancel' }))
  expect(close).toHaveBeenCalledWith(false)
})

it('takes a click beside the title as the end of the title only', async () => {
  typeTitle('Đái tháo đường')
  await clickBeside()
  expect(await screen.findByText('Đái tháo đường')).toBeInTheDocument()
  await clickBeside()
  expect(close).not.toHaveBeenCalled()
})

it('takes Escape in the title as the end of the title only', () => {
  typeTitle('Đái tháo đường')
  escape()
  expect(screen.getByText('sources.untitledNote')).toBeInTheDocument()
  expect(close).not.toHaveBeenCalled()
})
