import { useQuery } from '@tanstack/react-query'
import { insightsApi } from '@/lib/api/insights'

export function useInsight(id: string, options?: { enabled?: boolean }) {
  return useQuery({
    queryKey: ['insights', id],
    queryFn: () => insightsApi.get(id),
    enabled: options?.enabled !== false && !!id,
    gcTime: 0, // Asked for at every opening: an insight that is made again keeps its id
  })
}
