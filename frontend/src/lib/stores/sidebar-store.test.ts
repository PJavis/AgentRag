import { beforeEach, expect, it, vi } from 'vitest'

vi.unmock('@/lib/stores/sidebar-store') // mocked for all tests in test/setup.ts

beforeEach(() => vi.resetModules())

// Open, it takes 256 of a phone's 390 pixels and leaves the chat no room at all.
it.each([[390, true], [1440, false]])('starts folded at a width of %i: %s', async (width, folded) => {
  vi.stubGlobal('innerWidth', width)
  const { useSidebarStore } = await import('./sidebar-store')
  expect(useSidebarStore.getState().isCollapsed).toBe(folded)
})
