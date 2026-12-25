import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import type { NotebookResponse } from '@/lib/types/api'
import { NotebookHeader } from './NotebookHeader'

const update = vi.hoisted(() => vi.fn())
vi.mock('@/lib/hooks/use-notebooks', () => ({ useUpdateNotebook: () => ({ mutateAsync: update }) }))
vi.mock('./NotebookDeleteDialog', () => ({ NotebookDeleteDialog: () => null }))

it('takes the description away when its text is deleted', async () => {
  const notebook = { id: 'n', name: 'Tim mạch', description: 'Cũ', created: '2026-01-01', updated: '2026-01-01' } as NotebookResponse
  render(<NotebookHeader notebook={notebook} />)
  fireEvent.click(screen.getByText('Cũ'))
  const field = screen.getByPlaceholderText('notebooks.addDescription')
  fireEvent.change(field, { target: { value: '' } })
  fireEvent.blur(field)
  await vi.waitFor(() => expect(update).toHaveBeenCalled())
  // JSON leaves out undefined, and what is not sent stays as it was.
  expect(JSON.parse(JSON.stringify(update.mock.calls[0][0]))).toEqual({ id: 'n', data: { description: '' } })
})
