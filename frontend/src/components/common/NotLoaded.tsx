'use client'

import { Button } from '@/components/ui/button'
import { useTranslation } from '@/lib/hooks/use-translation'
import { getApiErrorMessage } from '@/lib/utils/error-handler'

/** Shown instead of an editor until the stored text is loaded: saving an empty editor would replace that text. */
export function NotLoaded({ error, onRetry }: { error: Error | null; onRetry: () => void }) {
  const { t } = useTranslation()
  return (
    <div className="flex-1 flex flex-col items-center justify-center gap-3 px-6 py-10">
      {error ? (
        <>
          <p className="text-sm text-destructive">
            {`${t('common.error')}: ${getApiErrorMessage(error, (key) => t(key))}`}
          </p>
          <Button type="button" variant="outline" size="sm" onClick={() => onRetry()}>
            {t('common.retry')}
          </Button>
        </>
      ) : (
        <span className="text-sm text-muted-foreground">{t('common.loading')}</span>
      )}
    </div>
  )
}
