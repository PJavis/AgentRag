import { beforeEach, expect, it, vi } from 'vitest'
import { useAuthStore } from './auth-store'

vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))

const session = () => {
  const { isAuthenticated, token, isCheckingAuth } = useAuthStore.getState()
  return { isAuthenticated, token, isCheckingAuth }
}
const signedIn = { isAuthenticated: true, token: 'good', isCheckingAuth: false }

beforeEach(() => {
  useAuthStore.setState({ ...signedIn, lastAuthCheck: null })
  vi.spyOn(console, 'error').mockImplementation(() => {})
})

// A reload while the API restarted, or after too many requests, signed the user out.
it.each([429, 500, 502, 503])('stays signed in when the check is answered with %i', async (status) => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status })))
  expect(await useAuthStore.getState().checkAuth()).toBe(true)
  expect(session()).toEqual(signedIn)
})

it('stays signed in when the server cannot be reached', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
  expect(await useAuthStore.getState().checkAuth()).toBe(true)
  expect(session()).toEqual(signedIn)
})

it('signs out when the server refuses the token', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 401 })))
  expect(await useAuthStore.getState().checkAuth()).toBe(false)
  expect(session()).toEqual({ isAuthenticated: false, token: null, isCheckingAuth: false })
})
