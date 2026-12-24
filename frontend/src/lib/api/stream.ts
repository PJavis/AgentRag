import { getApiUrl } from '@/lib/config'
import { useAuthStore } from '@/lib/stores/auth-store'
import { signInAgain } from '@/lib/utils/page-before-login'

/** A question whose answer comes piece by piece, which axios cannot read. */
export async function postForStream(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  const token = useAuthStore.getState().token
  const response = await fetch(`${await getApiUrl()}/api${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token && { Authorization: `Bearer ${token}` }),
    },
    body: JSON.stringify(body),
    signal,
  })
  if (response.status === 401) signInAgain(token)
  return response
}
