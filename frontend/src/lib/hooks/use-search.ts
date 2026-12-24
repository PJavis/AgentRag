import { useMutation } from '@tanstack/react-query'
import { toast } from 'sonner'
import { useTranslation } from '@/lib/hooks/use-translation'
import { getApiErrorMessage } from '@/lib/utils/error-handler'
import { searchApi } from '@/lib/api/search'
import { SearchRequest } from '@/lib/types/search'

export function useSearch() {
  const { t } = useTranslation()
  return useMutation({
    // Results come best first.
    mutationFn: (params: SearchRequest) => searchApi.search(params),
    onError: (error: Error) => {
      toast.error(t('apiErrors.searchFailed'), {
        description: getApiErrorMessage(error, (key) => t(key))
      })
    }
  })
}
