import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { SourceDialog } from './SourceDialog'

vi.mock('./SourceDetailContent', () => ({
  SourceDetailContent: ({ sourceId, onChatClick }: { sourceId: string; onChatClick: () => void }) =>
    <button onClick={onChatClick}>{sourceId}</button>,
}))

// The chat of a source is kept under its plain id.
it.each(['7f0c', 'source:7f0c'])('opens %s and its chat under the plain id', (sourceId) => {
  const open = vi.spyOn(window, 'open').mockReturnValue(null)
  render(<SourceDialog open onOpenChange={vi.fn()} sourceId={sourceId} />)
  fireEvent.click(screen.getByRole('button', { name: '7f0c' }))
  expect(open).toHaveBeenCalledExactlyOnceWith('/sources/7f0c', '_blank')
  open.mockRestore()
})
