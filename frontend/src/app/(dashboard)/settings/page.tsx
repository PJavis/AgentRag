'use client'

import { useEffect, useState } from 'react'
import { AppShell } from '@/components/layout/AppShell'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { getConfig } from '@/lib/config'
import { useModels } from '@/lib/hooks/use-models'
import { useTranslation } from '@/lib/hooks/use-translation'

/** What runs. Read only: models and keys are set in `.env` on the server. */
export default function SettingsPage() {
  const { t } = useTranslation()
  const { data: models, isLoading, isError } = useModels()
  const [version, setVersion] = useState('')

  useEffect(() => {
    getConfig().then((config) => setVersion(config.version)).catch(() => {})
  }, [])

  return (
    <AppShell>
      <div className="flex-1 overflow-y-auto">
        <div className="p-6 max-w-4xl space-y-6">
          <h1 className="text-2xl font-bold">{t('navigation.settings')}</h1>

          <Card>
            <CardHeader>
              <CardTitle>{t('navigation.models')}</CardTitle>
              <CardDescription>{t('settings.setInEnv')}</CardDescription>
            </CardHeader>
            <CardContent>
              {isLoading && <LoadingSpinner size="sm" />}
              {isError && <p className="text-sm text-destructive">{t('common.error')}</p>}
              <ul className="divide-y">
                {models?.map((model) => (
                  <li key={model.id} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-2 text-sm">
                    <span className="w-48 text-muted-foreground">{t(`settings.modelUse.${model.type}`)}</span>
                    <code>{model.name}</code>
                    <Badge variant="outline">{model.provider}</Badge>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>

          {version && (
            <p className="text-sm text-muted-foreground">{t('common.version')} {version}</p>
          )}
        </div>
      </div>
    </AppShell>
  )
}
