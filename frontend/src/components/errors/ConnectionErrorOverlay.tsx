'use client'

import { useState } from 'react'
import { Card } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible'
import { Server, ChevronDown } from 'lucide-react'
import { ConnectionError } from '@/lib/types/config'
import { useTranslation } from '@/lib/hooks/use-translation'

interface ConnectionErrorOverlayProps {
  error: ConnectionError
  onRetry: () => void
}

export function ConnectionErrorOverlay({
  error,
  onRetry,
}: ConnectionErrorOverlayProps) {
  const { t } = useTranslation()
  const [showDetails, setShowDetails] = useState(false)

  return (
    <div
      className="fixed inset-0 bg-background z-50 flex items-center justify-center p-4"
      role="alert"
      aria-live="assertive"
      aria-atomic="true"
    >
      <Card className="max-w-2xl w-full p-8 space-y-6">
        {/* Error icon and title */}
        <div className="flex items-center gap-4">
          <Server className="w-12 h-12 text-destructive" aria-hidden="true" />
          <div>
            <h1 className="text-2xl font-bold" id="error-title">
              {t('connectionErrors.apiTitle')}
            </h1>
            <p className="text-muted-foreground">{t('connectionErrors.apiDesc')}</p>
          </div>
        </div>

        {/* Troubleshooting instructions */}
        <div className="space-y-4 border-l-4 border-primary pl-4">
          <h2 className="font-semibold">{t('connectionErrors.troubleshooting')}</h2>
          <ul className="list-disc list-inside space-y-2 text-sm">
            <li>{t('connectionErrors.apiUnreachable1')}</li>
            <li>{t('connectionErrors.apiUnreachable2')}</li>
            <li>{t('connectionErrors.apiUnreachable3')}</li>
          </ul>

          <h2 className="font-semibold mt-4">{t('connectionErrors.quickFixes')}</h2>
          <code className="block bg-muted p-4 rounded text-xs">
            docker compose ps api
            <br />
            docker compose logs --tail 50 api
          </code>
        </div>

        {/* Collapsible technical details */}
        {error.details && (
          <Collapsible open={showDetails} onOpenChange={setShowDetails}>
            <CollapsibleTrigger asChild>
              <Button variant="ghost" size="sm" className="w-full justify-between">
                <span>{t('connectionErrors.showTechnical')}</span>
                <ChevronDown
                  className={`w-4 h-4 transition-transform ${
                    showDetails ? 'rotate-180' : ''
                  }`}
                />
              </Button>
            </CollapsibleTrigger>
            <CollapsibleContent className="pt-4">
              <div className="space-y-2 text-sm bg-muted p-4 rounded font-mono">
                {error.details.attemptedUrl && (
                  <div>
                    <strong>{t('connectionErrors.attemptedUrl')}:</strong> {error.details.attemptedUrl}
                  </div>
                )}
                {error.details.message && (
                  <div>
                    <strong>{t('connectionErrors.message')}:</strong> {error.details.message}
                  </div>
                )}
                {error.details.technicalMessage && (
                  <div>
                    <strong>{t('connectionErrors.technicalDetails')}:</strong>{' '}
                    {error.details.technicalMessage}
                  </div>
                )}
                {error.details.stack && (
                  <div>
                    <strong>{t('connectionErrors.stackTrace')}:</strong>
                    <pre className="mt-2 overflow-x-auto text-xs">
                      {error.details.stack}
                    </pre>
                  </div>
                )}
              </div>
            </CollapsibleContent>
          </Collapsible>
        )}

        {/* Retry button */}
        <div className="pt-4 border-t">
          <Button onClick={onRetry} className="w-full" size="lg">
            {t('connectionErrors.retryLabel')}
          </Button>
          <p className="text-xs text-muted-foreground text-center mt-2">
            {t('connectionErrors.retryHint')}
          </p>
        </div>
      </Card>
    </div>
  )
}
