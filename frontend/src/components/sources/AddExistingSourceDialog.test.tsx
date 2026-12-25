import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { sourcesApi } from '@/lib/api/sources'
import { AddExistingSourceDialog } from './AddExistingSourceDialog'

const add = vi.hoisted(() => vi.fn().mockResolvedValue({}))
vi.mock('@/lib/hooks/use-sources', () => ({
  useSources: () => ({ data: [] }),
  useAddSourcesToNotebook: () => ({ mutateAsync: add, isPending: false }),
}))
vi.mock('@/lib/api/sources', () => ({
  sourcesApi: { list: vi.fn().mockResolvedValue([
    { id: 'a1', title: 'Phác đồ tim mạch', created: '2025-01-01' }, { id: 'c3', title: 'Khác', created: '2025-01-01' }]) },
}))
vi.mock('@/lib/api/search', () => ({
  searchApi: { search: vi.fn().mockResolvedValue({
    results: [{ id: 'b2', parent_id: 'source:b2', title: 'Dược thư', created: '2025-01-01' }] }) },
}))

it('finds sources by name and by text, and adds the one that was ticked', async () => {
  render(<AddExistingSourceDialog open onOpenChange={vi.fn()} notebookId="n" />)
  await screen.findByText('Khác')
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'phác đồ' } })

  await screen.findByText('Dược thư')
  expect(screen.getAllByRole('heading', { level: 4 }).map((h) => h.textContent)).toEqual(['Phác đồ tim mạch', 'Dược thư'])
  fireEvent.click(screen.getAllByRole('checkbox')[1])
  fireEvent.click(screen.getByRole('button', { name: /add ?selected/i }))

  await vi.waitFor(() => expect(add).toHaveBeenCalledWith({ notebookId: 'n', sourceIds: ['b2'] }))
})

it('finds a file name whose accents are letters of their own, as a Mac writes them', async () => {
  const title = 'Phác đồ gan.pdf'.normalize('NFD')
  vi.mocked(sourcesApi.list).mockResolvedValueOnce([{ id: 'm', title, created: '2025-01-01' }] as never)
  render(<AddExistingSourceDialog open onOpenChange={vi.fn()} notebookId="n" />)
  await screen.findByText(title)
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'phác đồ' } })
  await screen.findByText('Dược thư')
  expect(screen.queryByText(title)).toBeInTheDocument()
})
