import { render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import SettingsPage from './page'

vi.mock('@/components/layout/AppShell', () => ({ AppShell: ({ children }: { children: React.ReactNode }) => children }))
vi.mock('@/lib/hooks/use-models', () => ({
  useModels: () => ({
    data: [
      { id: 'a', name: 'deepseek-v4-flash', provider: 'deepseek', type: 'language' },
      { id: 'e', name: 'bge-m3', provider: 'ollama', type: 'embedding' },
    ],
  }),
}))
vi.mock('@/lib/config', () => ({ getConfig: async () => ({ version: '0.7.0' }) }))

it('shows what runs and says where to change it, without a control that does nothing', async () => {
  render(<SettingsPage />)

  expect(screen.getAllByRole('listitem').map((row) => row.textContent)).toEqual([
    'settings.modelUse.languagedeepseek-v4-flashdeepseek',
    'settings.modelUse.embeddingbge-m3ollama',
  ])
  expect(screen.getByText('settings.setInEnv')).toBeInTheDocument()
  expect(await screen.findByText(/0\.7\.0/)).toBeInTheDocument()
  expect(screen.queryAllByRole('button')).toEqual([])
  expect(screen.queryAllByRole('combobox')).toEqual([])
})
