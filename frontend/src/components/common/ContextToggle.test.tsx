import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { ContextToggle } from './ContextToggle'

it('a source or note is either in the context or not', () => {
  const onChange = vi.fn()
  const { rerender } = render(<ContextToggle mode="full" onChange={onChange} />)
  fireEvent.click(screen.getByRole('button'))
  rerender(<ContextToggle mode="off" onChange={onChange} />)
  fireEvent.click(screen.getByRole('button'))
  expect(onChange.mock.calls).toEqual([['off'], ['full']])
})
