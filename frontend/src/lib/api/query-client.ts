import { QueryClient } from '@tanstack/react-query'

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5 * 60 * 1000, // 5 minutes
      gcTime: 10 * 60 * 1000, // 10 minutes
      retry: 2,
      refetchOnWindowFocus: false,
      // The server may run on this very computer or in the same building: whether
      // there is internet says nothing about it. By default a request waits for the
      // internet, and meanwhile a list looks empty.
      networkMode: 'always',
      refetchOnReconnect: true,
    },
    // A delete that waited was carried out when nobody expected it any more.
    mutations: { networkMode: 'always' },
  },
})

export const QUERY_KEYS = {
  notebooks: ['notebooks'] as const,
  notebook: (id: string) => ['notebooks', id] as const,
  notes: (notebookId?: string) => ['notes', notebookId] as const,
  // Not below `notes`: saving or deleting any note would load the one in the editor again,
  // and what somebody else has saved would replace what is being written.
  note: (id: string) => ['note', id] as const,
  sources: (notebookId?: string) => ['sources', notebookId] as const,
  sourcesInfinite: (notebookId: string) => ['sources', 'infinite', notebookId] as const,
  source: (id: string) => ['sources', id] as const,
  settings: ['settings'] as const,
  // `scope`: 'notebook:<id>' or 'source:<id>'
  chatSessions: (scope: string) => ['chat', scope, 'sessions'] as const,
  chatSession: (scope: string, sessionId: string) => ['chat', scope, 'session', sessionId] as const,
}
