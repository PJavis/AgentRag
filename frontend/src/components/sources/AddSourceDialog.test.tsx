import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { AddSourceDialog } from './AddSourceDialog'

const create = vi.hoisted(() => vi.fn().mockResolvedValue({}))
vi.mock('@/lib/hooks/use-sources', () => ({ useCreateSource: () => ({ mutateAsync: create, isPending: false }) }))
vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebooks: () => ({ data: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-transformations', () => ({ useTransformations: () => ({ data: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-settings', () => ({ useSettings: () => ({ data: undefined }) }))

// Web links always failed ("not yet supported"), and the last step offered
// choices that the server never read.
it('offers what the server does: a file or a text, then the notebooks', () => {
  render(<AddSourceDialog open onOpenChange={vi.fn()} defaultNotebookId="n" />)
  expect(screen.getAllByRole('tab').map((tab) => tab.textContent)).toEqual(
    [expect.stringMatching(/upload/i), expect.stringMatching(/text/i)])
  expect(screen.queryByText('3')).toBeNull()
})

it('sends the title with the text', async () => {
  render(<AddSourceDialog open onOpenChange={vi.fn()} defaultNotebookId="n" />)
  fireEvent.mouseDown(screen.getAllByRole('tab').at(-1)!, { button: 0 })
  fireEvent.change(document.querySelector('#content')!, { target: { value: 'Metformin' } })
  fireEvent.change(document.querySelector('#source-title')!, { target: { value: 'Phác đồ' } })
  fireEvent.click(await screen.findByRole('button', { name: /done/i }))

  await vi.waitFor(() => expect(create).toHaveBeenCalledWith(
    { type: 'text', content: 'Metformin', title: 'Phác đồ', notebooks: ['n'], async_processing: true }))
})
