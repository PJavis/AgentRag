import { AxiosError } from 'axios'
import { expect, it, vi } from 'vitest'
import { apiClient } from './client'
import { sourcesApi } from './sources'

vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))

const answer = (status: number) => {
  apiClient.defaults.adapter = async (config) => {
    const response = { status, statusText: '', headers: {}, config, data: null }
    if (config.validateStatus!(status)) return response
    throw new AxiosError('refused', undefined, config, null, response)
  }
}

// Somebody else was faster. It stayed ticked, and every further try failed as well.
it('takes a document that is gone already as deleted', async () => {
  answer(404)
  await expect(sourcesApi.delete('s')).resolves.toBeUndefined()
  answer(503)
  await expect(sourcesApi.delete('s')).rejects.toThrow('refused')
})
