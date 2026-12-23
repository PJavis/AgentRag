import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import type { Citation } from '@/lib/types/api'
import { StreamingResponse } from './StreamingResponse'

const openOriginal = vi.hoisted(() => vi.fn().mockResolvedValue(true))
vi.mock('@/lib/utils/open-original', () => ({ openOriginalAtPage: openOriginal, citationPage: () => 4 }))

it('a citation number in the answer opens the page it cites', async () => {
  const citation = { document_title: 'Phác đồ', source_id: 's1', source_type: 'pdf', excerpt: '500 mg' } as unknown as Citation
  render(<StreamingResponse isStreaming={false} answer="Liều 500 mg [1]." citations={[citation]} />)

  fireEvent.click(screen.getByText('1'))

  await vi.waitFor(() => expect(openOriginal).toHaveBeenCalledWith('s1', 4, 'pdf'))
})
