import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import { useAuthStore } from '@/lib/stores/auth-store'
import { LoginForm } from './LoginForm'

const router = vi.hoisted(() => ({ push: vi.fn() })) // one object, as in the app: effects depend on it
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '', getConfig: async () => ({ apiUrl: '', version: '1' }) }))

const status = { auth_enabled: true, allow_signup: true, providers: { password: true, google: false } }
const answer = vi.fn()

beforeEach(() => {
  sessionStorage.clear()
  router.push.mockClear()
  useAuthStore.setState({ isAuthenticated: false, token: null, authRequired: null })
  vi.stubGlobal('fetch', async (url: string) =>
    url.endsWith('/api/auth/login') ? answer() : new Response(JSON.stringify(status), { status: 200 }))
})

async function signIn() {
  render(<LoginForm />)
  fireEvent.change(await screen.findByPlaceholderText(/email/i), { target: { value: 'a@b.vn' } })
  fireEvent.change(screen.getByPlaceholderText('Mật khẩu'), { target: { value: 'secret-1' } })
  fireEvent.submit(document.querySelector('form')!)
}

it('shows the reason that the server gives', async () => {
  answer.mockReturnValue(new Response(JSON.stringify({ detail: 'Invalid email or password' }), { status: 401 }))
  await signIn()
  expect(await screen.findByText('Invalid email or password')).toBeTruthy()
})

// A refused request body comes with a list of objects, which React cannot show:
// the whole page was replaced by an error.
it('stays on the page when the server lists the fields it refused', async () => {
  answer.mockReturnValue(new Response(
    JSON.stringify({ detail: [{ type: 'string_too_short', loc: ['body', 'email'], msg: 'too short' }] }), { status: 422 }))
  await signIn()
  expect(await screen.findByText(/422/)).toBeTruthy()
})

// A link to a notebook, or a session that had run out, ended on the list of notebooks.
it.each([['/notebooks/n1?tab=chat', '/notebooks/n1?tab=chat'], [null, '/notebooks']])(
  'after the sign-in it opens the page that was asked for (%s)', async (asked, opened) => {
    if (asked) sessionStorage.setItem('redirectAfterLogin', asked)
    answer.mockReturnValue(new Response(JSON.stringify({ access_token: 'jwt' }), { status: 200 }))
    await signIn()
    await vi.waitFor(() => expect(router.push).toHaveBeenCalled())
    expect(router.push.mock.calls.map(([path]) => path)).toEqual([opened])
  })
