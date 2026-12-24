import type { Citation } from './api'

// Search types
export interface SearchRequest {
  query: string
  type: 'text' | 'vector'
  limit: number
  search_sources: boolean
  search_notes: boolean
  minimum_score: number
}

export interface SearchResult {
  id: string
  title: string | null // a note may have none
  parent_id: string // "source:<id>" or "note:<id>"
  final_score: number | null // reranker probability; null when nothing scored it
  matches: string[]
  type: 'source' | 'note'
  created: string
  updated: string
}

export interface SearchResponse {
  results: SearchResult[]
  total_count: number
  search_type: string
}

// Ask types
export interface AskRequest {
  question: string
}

/** One `data: ` line of POST /search/ask. */
export interface AskStreamEvent {
  type: 'answer' | 'final_answer' | 'complete' | 'error'
  content?: string
  citations?: Citation[]
  message?: string
}
