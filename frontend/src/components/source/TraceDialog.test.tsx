import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { TraceDialog, tagCorrective } from './TraceDialog'
import type { NotebookChatMessage } from '@/lib/types/api'

describe('tagCorrective', () => {
  it('flags corrective entries', () => {
    const tagged = tagCorrective([
      { tool_name: 'a', corrective: true },
      { tool_name: 'b' },
    ])
    expect(tagged.map((e) => e.isCorrective)).toEqual([true, false])
  })
})

describe('TraceDialog', () => {
  const base: NotebookChatMessage = {
    id: '1', type: 'ai', content: 'a',
    timings_ms: { total: 100, answer: 50 },
  }
  it('shows fast-path explainer when reasoning_path=fast', () => {
    render(<TraceDialog open onOpenChange={() => {}}
      message={{ ...base, reasoning_path: 'fast' }} />)
    expect(screen.getByText(/fast path/i)).toBeInTheDocument()
  })
  it('labels a corrective tool entry', () => {
    render(<TraceDialog open onOpenChange={() => {}}
      message={{ ...base, tool_trace: [{ tool_name: 'search_hybrid_kg', corrective: true }] }} />)
    expect(screen.getByText(/corrective/i)).toBeInTheDocument()
  })
  it('shows the retrieval mode of a tool', () => {
    render(<TraceDialog open onOpenChange={() => {}}
      message={{ id: '1', type: 'ai', content: 'a',
        tool_trace: [{ tool_name: 'search_hybrid_kg',
          tool_output: { mode: 'hybrid_kg' } }] }} />)
    expect(screen.getByText('hybrid_kg')).toBeInTheDocument()
  })
})
