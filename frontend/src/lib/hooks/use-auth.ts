'use client'

import { useAuthStore } from '@/lib/stores/auth-store'
import { leaveForGood } from '@/lib/utils/page-before-login'
import { useEffect } from 'react'

export function useAuth() {
  const {
    isAuthenticated,
    isLoading,
    error,
    logout,
    checkAuth,
    checkAuthRequired,
    hasHydrated,
    authRequired
  } = useAuthStore()

  useEffect(() => {
    // Only check auth after the store has hydrated from localStorage
    if (hasHydrated) {
      // First check if auth is required
      if (authRequired === null) {
        checkAuthRequired().then((required) => {
          // If auth is required, check if we have valid credentials
          if (required) {
            checkAuth()
          }
        }).catch(() => {}) // The store holds the outcome
      } else if (authRequired) {
        // Auth is required, check credentials
        checkAuth()
      }
      // If authRequired === false, we're already authenticated (set in checkAuthRequired)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasHydrated, authRequired])

  const handleLogout = () => {
    leaveForGood()
    logout()
    // Loaded anew, not router.push: the next person at this computer must not find
    // in the tab what it has loaded for the one before.
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination
    window.location.href = '/login'
  }

  // A new browser does not know yet whether there is a sign-in at all. If the
  // server cannot be asked, there is an error, and the sign-in page comes.
  const isUnknown = !isAuthenticated && authRequired === null && !error

  return {
    isAuthenticated,
    isLoading: isLoading || !hasHydrated || isUnknown, // Treat lack of hydration as loading
    logout: handleLogout
  }
}
