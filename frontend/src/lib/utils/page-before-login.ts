// The page somebody wanted when the sign-in came in between: a link that was
// opened without a session, or a session that ran out. Per tab, so it also
// survives the way to Google and back.
const KEY = 'redirectAfterLogin'

// Whoever signs out has finished. The next person may be somebody else.
let signedOut = false
export const leaveForGood = () => { signedOut = true }

export function rememberPage() {
  // Requests of the page that was left are refused a moment later.
  if (signedOut || window.location.pathname === '/login') return
  sessionStorage.setItem(KEY, window.location.pathname + window.location.search)
}

/** The server refused the session: sign in, and come back to this page. */
export function signInAgain(token: string | null | undefined) {
  // Without a sign-in (see auth-store.ts) there is no page that could help
  if (token === 'not-required' || typeof window === 'undefined') return
  localStorage.removeItem('auth-storage')
  rememberPage()
  window.location.href = '/login'
}

export const pageBeforeLogin = () => sessionStorage.getItem(KEY) ?? '/notebooks'

export function forgetPage() {
  signedOut = false
  sessionStorage.removeItem(KEY)
}
