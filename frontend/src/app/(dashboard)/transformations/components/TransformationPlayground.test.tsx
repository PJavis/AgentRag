import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { TransformationPlayground } from './TransformationPlayground'
import { Transformation } from '@/lib/types/transformations'

const run = vi.hoisted(() => vi.fn(async () => ({ output: 'Kết quả' })))
vi.mock('@/lib/hooks/use-transformations', () => ({
  useExecuteTransformation: () => ({ mutateAsync: run, isPending: false }),
}))
vi.mock('@/lib/hooks/use-models', () => ({ useModels: () => ({ data: [] }) }))

const summary = { id: 't', name: 'summary' } as Transformation

// It asked for a model first, and the server ignored the choice.
it('runs with a transformation and a text', async () => {
  render(<TransformationPlayground transformations={[summary]} selectedTransformation={summary} />)
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Metformin' } })
  fireEvent.click(screen.getByRole('button', { name: /runTest/ }))

  expect(await screen.findByText('Kết quả')).toBeInTheDocument()
  expect(run).toHaveBeenCalledWith({ transformation_id: 't', input_text: 'Metformin' })
})
