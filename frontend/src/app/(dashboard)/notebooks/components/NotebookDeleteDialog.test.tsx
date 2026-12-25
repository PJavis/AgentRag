import { render, screen } from '@testing-library/react'
import { AxiosError } from 'axios'
import { expect, it, vi } from 'vitest'
import { NotebookDeleteDialog } from './NotebookDeleteDialog'

const preview = vi.hoisted(() => vi.fn())
vi.mock('@/lib/hooks/use-notebooks', () => ({
  useNotebookDeletePreview: () => ({ isLoading: false, error: null, ...preview() }),
  useDeleteNotebook: () => ({ mutateAsync: vi.fn(), isPending: false }),
}))

const show = () => render(<NotebookDeleteDialog open onOpenChange={vi.fn()} notebookId="n" notebookName="N" />)

it('names the notes, which are kept, without the red of what is deleted', () => {
  preview.mockReturnValue({ data: { note_count: 2, exclusive_source_count: 0, shared_source_count: 0 } })
  show()
  expect(screen.getByText('notebooks.deleteNotebookNotes')).not.toHaveClass('text-destructive')
})

it.each([
  [404, { detail: 'Notebook not found' }, 'common.error: apiErrors.notebookNotFound'],
  [500, 'Internal Server Error', 'common.error: apiErrors.genericError'],
])('says in the language of the reader why it cannot tell what will be deleted (%i)', (status, data, text) => {
  const response = { status, data } as AxiosError['response']
  preview.mockReturnValue({ error: new AxiosError(`Request failed with status code ${status}`, undefined, undefined, null, response) })
  show()
  expect(screen.getByText(text)).toBeTruthy()
})
