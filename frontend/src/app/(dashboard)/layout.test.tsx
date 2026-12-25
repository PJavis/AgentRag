import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { useAuth } from '@/lib/hooks/use-auth'
import { useAuthStore } from '@/lib/stores/auth-store'
import { forgetPage, pageBeforeLogin, rememberPage } from '@/lib/utils/page-before-login'
import DashboardLayout from './layout'

const router = vi.hoisted(() => ({ push: vi.fn() })) // one object, as in the app: effects depend on it
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.unmock('@/lib/hooks/use-auth')
vi.mock('@/lib/hooks/use-create-dialogs', () => ({ CreateDialogsProvider: ({ children }: { children: React.ReactNode }) => children }))
vi.mock('@/components/providers/ModalProvider', () => ({ ModalProvider: () => null }))
vi.mock('@/components/common/CommandPalette', () => ({ CommandPalette: () => null }))

const status = vi.fn<() => Promise<Response>>()
const answer = (body: object) => async () => new Response(JSON.stringify(body), { status: 200 })

// A browser that has never been here
beforeEach(() => {
  forgetPage()
  router.push.mockClear()
  window.history.pushState({}, '', '/sources/s1?tab=chat')
  useAuthStore.setState({ isAuthenticated: false, token: null, authRequired: null, error: null })
  vi.stubGlobal('fetch', () => status())
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => { vi.unstubAllGlobals() })

// It went by way of the sign-in page, which sends everybody on to the notebooks.
it('opens the page of a link when there is no sign-in', async () => {
  status.mockImplementation(answer({ auth_enabled: false }))
  render(<DashboardLayout>the page</DashboardLayout>)
  expect(await screen.findByText('the page')).toBeTruthy()
  expect(router.push).not.toHaveBeenCalled()
})

it.each([
  ['a sign-in is needed', answer({ auth_enabled: true })],
  ['the server fails', async () => new Response('', { status: 502 })],
  ['the server cannot be reached', async () => { throw new TypeError('Failed to fetch') }],
])('leads to the sign-in and remembers the page when %s', async (_, outcome) => {
  status.mockImplementation(outcome)
  render(<DashboardLayout>the page</DashboardLayout>)
  await waitFor(() => expect(router.push).toHaveBeenCalledWith('/login'))
  expect(status).toHaveBeenCalled()
  expect(pageBeforeLogin()).toBe('/sources/s1?tab=chat')
  expect(screen.queryByText('the page')).toBeNull()
})

const signedIn = { isAuthenticated: true, token: 'jwt', authRequired: true, lastAuthCheck: null }

function Page() {
  const { logout } = useAuth()
  return <button onClick={logout}>Sign out</button>
}

it('remembers the page when the session has run out', async () => {
  useAuthStore.setState(signedIn)
  status.mockImplementation(async () => new Response('', { status: 401 }))
  render(<DashboardLayout><Page /></DashboardLayout>)
  await waitFor(() => expect(router.push).toHaveBeenCalledWith('/login'))
  expect(pageBeforeLogin()).toBe('/sources/s1?tab=chat')
})

// The next person at this computer came to the page of the one before.
it('does not remember the page of somebody who signs out', async () => {
  const tab = { pathname: '/sources/s1', search: '?tab=chat', href: '' }
  vi.stubGlobal('location', tab)
  useAuthStore.setState(signedIn)
  status.mockImplementation(answer([]))
  render(<DashboardLayout><Page /></DashboardLayout>)
  fireEvent.click(await screen.findByText('Sign out'))
  // Loaded anew: the tab forgets what it has shown, the activity of that person for example.
  expect(tab.href).toBe('/login')
  rememberPage() // a request that was still under way is refused
  expect(pageBeforeLogin()).toBe('/notebooks')

  // The session of the next person counts again.
  act(() => useAuthStore.setState(signedIn))
  rememberPage()
  expect(pageBeforeLogin()).toBe('/sources/s1?tab=chat')
})
