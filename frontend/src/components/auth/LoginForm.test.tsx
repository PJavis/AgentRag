import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import { LoginForm } from './LoginForm'

const router = vi.hoisted(() => ({ push: vi.fn() })) // one object, as in the app: effects depend on it
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '', getConfig: async () => ({ apiUrl: '', version: '1' }) }))

const status = { auth_enabled: true, allow_signup: true, providers: { password: true, google: false } }
const refusal = vi.fn()

beforeEach(() => {
  vi.stubGlobal('fetch', async (url: string) =>
    url.endsWith('/api/auth/login') ? refusal() : new Response(JSON.stringify(status), { status: 200 }))
})

async function signIn() {
  render(<LoginForm />)
  fireEvent.change(await screen.findByPlaceholderText(/email/i), { target: { value: 'a@b.vn' } })
  fireEvent.change(screen.getByPlaceholderText('Mật khẩu'), { target: { value: 'secret-1' } })
  fireEvent.submit(document.querySelector('form')!)
}

it('shows the reason that the server gives', async () => {
  refusal.mockReturnValue(new Response(JSON.stringify({ detail: 'Invalid email or password' }), { status: 401 }))
  await signIn()
  expect(await screen.findByText('Invalid email or password')).toBeTruthy()
})

// A refused request body comes with a list of objects, which React cannot show:
// the whole page was replaced by an error.
it('stays on the page when the server lists the fields it refused', async () => {
  refusal.mockReturnValue(new Response(
    JSON.stringify({ detail: [{ type: 'string_too_short', loc: ['body', 'email'], msg: 'too short' }] }), { status: 422 }))
  await signIn()
  expect(await screen.findByText(/422/)).toBeTruthy()
})
