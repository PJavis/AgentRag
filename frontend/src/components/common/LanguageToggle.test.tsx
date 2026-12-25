import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import { LanguageToggle } from './LanguageToggle'
import { languages } from '@/lib/locales'

it('lists every language by its own name', async () => {
  render(<LanguageToggle />)
  fireEvent.keyDown(screen.getByRole('button'), { key: 'Enter' })

  const names = (await screen.findAllByRole('menuitem')).map((item) => item.textContent)
  expect(names).toEqual(languages.map((l) => l.label))
  expect(names).toContain('Tiếng Việt')
})
