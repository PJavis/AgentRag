import { beforeEach, expect, it } from 'vitest'
import { forgetPage, pageBeforeLogin, rememberPage } from './page-before-login'

beforeEach(() => sessionStorage.clear())

it('keeps the page when a request of that page is refused after the way to the sign-in', () => {
  window.history.pushState({}, '', '/notebooks/n1?tab=chat')
  rememberPage()
  window.history.pushState({}, '', '/login')
  rememberPage()
  expect(pageBeforeLogin()).toBe('/notebooks/n1?tab=chat')
  forgetPage()
  expect(pageBeforeLogin()).toBe('/notebooks')
})
