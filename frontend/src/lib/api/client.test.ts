import { AxiosError } from 'axios'
import { beforeEach, expect, it, vi } from 'vitest'
import { useAuthStore } from '@/lib/stores/auth-store'
import { pageBeforeLogin } from '@/lib/utils/page-before-login'
import { apiClient } from './client'
import { searchApi } from './search'
import { sourceChatApi } from './source-chat'

vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))

const page = { pathname: '/activity', search: '?tab=chats', href: '' }

async function refusedWith(token: string) {
  localStorage.setItem('auth-storage', JSON.stringify({ state: { token, isAuthenticated: true } }))
  await expect(apiClient.get('/activity/summary')).rejects.toThrow('refused')
}

beforeEach(() => {
  sessionStorage.clear()
  page.href = ''
  vi.stubGlobal('location', page)
  apiClient.defaults.adapter = async (config) => {
    throw new AxiosError('refused', undefined, config, null,
      { status: 401, statusText: '', headers: {}, config, data: { detail: 'refused' } })
  }
})

it('asks for a new sign-in when the session has run out, and remembers the page', async () => {
  await refusedWith('a-jwt')
  expect(page.href).toBe('/login')
  expect(pageBeforeLogin()).toBe('/activity?tab=chats')
  expect(localStorage.getItem('auth-storage')).toBeNull()
})

// The sign-in page sends everybody on when sign-in is switched off. A page with
// one refused request went there and back until its tab was closed.
it('stays on the page when there is no sign-in', async () => {
  await refusedWith('not-required')
  expect(page.href).toBe('')
  expect(localStorage.getItem('auth-storage')).toContain('not-required')
})

// Their answers come piece by piece, past axios. The search page said "Invalid
// token" to every question until it was loaded again.
it.each([
  ['the search page', () => searchApi.askKnowledgeBase({ question: 'Liều?' })],
  ['the chat about a document', () => sourceChatApi.sendMessage('s', 'c', { message: 'Liều?' })],
])('does so for a question on %s too', async (_, ask) => {
  vi.stubGlobal('fetch', async () => Response.json({ detail: 'Invalid token' }, { status: 401 }))
  useAuthStore.setState({ token: 'a-jwt' })
  await expect(ask()).rejects.toThrow('Invalid token')
  expect(page.href).toBe('/login')
  expect(pageBeforeLogin()).toBe('/activity?tab=chats')

  page.href = ''
  useAuthStore.setState({ token: 'not-required' })
  await expect(ask()).rejects.toThrow('Invalid token')
  expect(page.href).toBe('')
})
