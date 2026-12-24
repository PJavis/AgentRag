import apiClient from './client'
import { postForStream } from './stream'
import { refusal } from '@/lib/utils/error-handler'
import { SearchRequest, SearchResponse, AskRequest } from '@/lib/types/search'

export const searchApi = {
  // Standard search (non-streaming)
  search: async (params: SearchRequest) => {
    const response = await apiClient.post<SearchResponse>('/search', params)
    return response.data
  },

  askKnowledgeBase: async (params: AskRequest, signal?: AbortSignal) => {
    const response = await postForStream('/search/ask', params, signal)
    if (!response.ok) throw await refusal(response)

    if (!response.body) {
      throw new Error('No response body received')
    }

    return response.body
  }
}
