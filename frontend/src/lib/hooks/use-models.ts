import { useQuery } from '@tanstack/react-query'
import { modelsApi } from '@/lib/api/models'

export function useModels() {
  return useQuery({ queryKey: ['models'], queryFn: () => modelsApi.list() })
}

export function useModelDefaults() {
  return useQuery({ queryKey: ['models', 'defaults'], queryFn: () => modelsApi.getDefaults() })
}
