import { render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import { ContextIndicator } from './ContextIndicator'

it.each([
  [0, 3, 'chat.searchesAll'],
  [1, 3, 'chat.searchesWithout'],
  [3, 3, 'chat.searchesAll'], // nothing ticked searches everything
  [0, 0, 'chat.searchesAll'],
])('with %i of %i un-ticked it says %s', (leftOut, loaded, text) => {
  render(<ContextIndicator leftOut={leftOut} loaded={loaded} />)
  expect(screen.getByText(text)).toBeInTheDocument()
})
