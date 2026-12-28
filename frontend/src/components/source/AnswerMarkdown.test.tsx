import { act, renderHook } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import type { Citation } from '@/lib/types/api'
import { useReferenceClicks } from './AnswerMarkdown'

const push = vi.hoisted(() => vi.fn())
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push }),
  usePathname: () => window.location.pathname,
  useSearchParams: () => new URLSearchParams(window.location.search),
}))
const openOriginal = vi.hoisted(() => vi.fn())
vi.mock('@/lib/utils/open-original', () => ({ openOriginalAtPage: openOriginal, citationPage: () => 4 }))

const citation = { source_id: 's', source_type: 'pdf' } as unknown as Citation
const goTo = (address: string) => window.history.pushState(null, '', address)

beforeEach(() => {
  push.mockClear()
  openOriginal.mockReset()
})

/** A click on a citation at this address, and what happens until its download has ended. */
async function clickSlowly(from: string, opened: boolean, meanwhile: (unmount: () => void) => void) {
  window.history.replaceState(null, '', from)
  let end: (opened: boolean) => void = () => {}
  openOriginal.mockReturnValue(new Promise<boolean>((resolve) => { end = resolve }))
  const { result, unmount } = renderHook(() => useReferenceClicks())
  let click = Promise.resolve()
  act(() => { click = result.current.handleCitationClick(citation) })
  meanwhile(unmount)
  await act(async () => { end(opened); await click })
}

// The app went back to the page of the click, and a note that was being written was lost.
it.each<[string, string, string]>([
  ['another notebook', '/notebooks/n', '/notebooks/m'],
  ['the window of a note', '/notebooks/n', '/notebooks/n?modal=note&id=x'],
  ['another search', '/search?q=a', '/search?q=b'],
])('leaves somebody alone who has gone on to %s before the download of the original fails', async (_, from, to) => {
  await clickSlowly(from, false, () => goTo(to))
  expect(push).not.toHaveBeenCalled()
})

it.each<[string, (unmount: () => void) => void]>([
  ['waits on the page', () => {}],
  ['has come back to it', (unmount) => { unmount(); goTo('/notebooks/m'); goTo('/notebooks/n?tab=a') }],
  ['has followed a link in its text', () => goTo('/notebooks/n?tab=a#user-content-fn-1')],
])('shows the document in its window to somebody who %s when the original cannot be shown', async (_, meanwhile) => {
  await clickSlowly('/notebooks/n?tab=a', false, meanwhile)
  expect(push).toHaveBeenCalledExactlyOnceWith('/notebooks/n?tab=a&modal=source&id=s', { scroll: false })
})

it('opens no window when the original is shown', async () => {
  await clickSlowly('/notebooks/n', true, () => {})
  expect(push).not.toHaveBeenCalled()
})
