import { render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { NotebookDeleteDialog } from './NotebookDeleteDialog'

vi.mock('@/lib/hooks/use-notebooks', () => ({
  useNotebookDeletePreview: () => ({
    data: { note_count: 2, exclusive_source_count: 0, shared_source_count: 0 }, isLoading: false, error: null,
  }),
  useDeleteNotebook: () => ({ mutateAsync: vi.fn(), isPending: false }),
}))

it('names the notes, which are kept, without the red of what is deleted', () => {
  render(<NotebookDeleteDialog open onOpenChange={vi.fn()} notebookId="n" notebookName="N" />)
  expect(screen.getByText('notebooks.deleteNotebookNotes')).not.toHaveClass('text-destructive')
})
