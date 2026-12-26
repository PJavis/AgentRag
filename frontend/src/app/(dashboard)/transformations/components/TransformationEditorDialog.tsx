'use client'

import { useEffect, useId } from 'react'
import { Controller, useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { Dialog, DialogContent, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Label } from '@/components/ui/label'
import { MarkdownEditor } from '@/components/ui/markdown-editor'
import { NotLoaded } from '@/components/common/NotLoaded'
import { useCreateTransformation, useIsSavingTransformation, useUpdateTransformation, useTransformation } from '@/lib/hooks/use-transformations'
import { Transformation } from '@/lib/types/transformations'
import { useTranslation } from '@/lib/hooks/use-translation'

const transformationSchema = z.object({
  name: z.string().min(1),
  title: z.string().min(1),
  description: z.string().optional(),
  prompt: z.string().min(1),
})

type TransformationFormData = z.infer<typeof transformationSchema>

interface TransformationEditorDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  transformation?: Transformation
}

export function TransformationEditorDialog({ open, onOpenChange, transformation }: TransformationEditorDialogProps) {
  const { t } = useTranslation()
  const nameId = useId()
  const titleId = useId()
  const descriptionId = useId()
  const promptId = useId()
  const isEditing = Boolean(transformation)
  const { data: fetchedTransformation, error: loadError, refetch } = useTransformation(transformation?.id, { enabled: open })
  // The text in the list can be from before the last save.
  const isMissing = isEditing && !fetchedTransformation
  const createTransformation = useCreateTransformation()
  const updateTransformation = useUpdateTransformation()
  const isUpdating = useIsSavingTransformation(transformation?.id)
  const isSaving = isEditing ? isUpdating : createTransformation.isPending

  const {
    control,
    handleSubmit,
    formState: { errors, isDirty },
    reset,
  } = useForm<TransformationFormData>({
    resolver: zodResolver(transformationSchema),
    defaultValues: {
      name: '',
      title: '',
      description: '',
      prompt: '',
    },
  })

  useEffect(() => {
    if (!open) {
      reset({ name: '', title: '', description: '', prompt: '' })
      return
    }

    reset({
      name: fetchedTransformation?.name ?? '',
      title: fetchedTransformation?.title ?? '',
      description: fetchedTransformation?.description ?? '',
      prompt: fetchedTransformation?.prompt ?? '',
    })
  }, [open, fetchedTransformation, reset])

  // A save that is still on its way when the window closes or shows another one has nothing to do with what comes next.
  useEffect(() => createTransformation.reset, [createTransformation.reset, open, transformation?.id])
  useEffect(() => updateTransformation.reset, [updateTransformation.reset, open, transformation?.id])

  const onSubmit = (data: TransformationFormData) => {
    // Not called any more after the reset of the mutation.
    const close = { onSuccess: () => onOpenChange(false) }
    if (transformation) {
      updateTransformation.mutate({
        id: transformation.id,
        data: {
          name: data.name,
          title: data.title || data.name,
          description: data.description || '',
          prompt: data.prompt,
        },
      }, close)
    } else {
      createTransformation.mutate({
        name: data.name,
        title: data.title || data.name,
        description: data.description || '',
        prompt: data.prompt,
      }, close)
    }
  }

  const handleClose = () => {
    reset()
    onOpenChange(false)
  }

  // A text is not to be lost by a slip; the buttons still close.
  const keepUnsaved = (e: Event) => {
    if (isDirty) e.preventDefault()
  }

  return (
    <Dialog open={open} onOpenChange={handleClose}>
      <DialogContent
        className="sm:max-w-4xl w-full max-h-[90vh] overflow-hidden p-0"
        onEscapeKeyDown={keepUnsaved}
        onInteractOutside={keepUnsaved}
      >
        <DialogTitle className="sr-only">
          {isEditing ? t('common.edit') : t('transformations.createNew')}
        </DialogTitle>
        <DialogDescription className="sr-only">
           {isEditing ? t('common.editTransformation') : t('transformations.createNew')}
        </DialogDescription>
        <form onSubmit={handleSubmit(onSubmit)} className="flex max-h-[90vh] flex-col">
          {isMissing ? (
            <NotLoaded error={loadError} onRetry={refetch} />
          ) : (
            // What is written while it is saved would be lost. The fields above the prompt are read-only, not disabled:
            // Enter in the name or title saves, and a disabled field loses the focus. Shift+Tab then leads to the page
            // behind the window.
            <>
              <div className="border-b px-6 py-4 space-y-4">
                <div>
                  <Label htmlFor={nameId} className="text-sm font-medium">
                    {t('transformations.name')}
                  </Label>
                  <Controller
                    control={control}
                    name="name"
                    render={({ field }) => (
                        <Input
                        id={nameId}
                        {...field}
                        readOnly={isSaving}
                        placeholder={t('transformations.namePlaceholder')}
                        autoComplete="off"
                      />
                    )}
                  />
                  {errors.name && (
                    <p className="text-sm text-red-600 mt-1">{errors.name.message}</p>
                  )}
                </div>

                <div>
                  <Label htmlFor={titleId} className="text-sm font-medium">
                    {t('common.title')}
                  </Label>
                  <Controller
                    control={control}
                    name="title"
                    render={({ field }) => (
                      <Input
                         id={titleId}
                         {...field}
                         readOnly={isSaving}
                         placeholder={t('transformations.titlePlaceholder')}
                         autoComplete="off"
                       />
                    )}
                  />
                </div>

                <div>
                   <Label htmlFor={descriptionId} className="text-sm font-medium">
                     {t('notebooks.addDescription').replace('...', '')}
                   </Label>
                  <Controller
                    control={control}
                    name="description"
                    render={({ field }) => (
                      <Textarea
                         id={descriptionId}
                         {...field}
                         readOnly={isSaving}
                         placeholder={t('transformations.descriptionPlaceholder')}
                         rows={2}
                         autoComplete="off"
                      />
                    )}
                  />
                </div>
              </div>

              <div className="flex-1 overflow-y-auto px-6 py-4">
                <Label htmlFor={promptId} className="text-sm font-medium">{t('transformations.systemPrompt')}</Label>
                <Controller
                  control={control}
                  name="prompt"
                  render={({ field }) => (
                    <fieldset disabled={isSaving} className="contents">
                      <MarkdownEditor
                        key={transformation?.id ?? 'new-transformation'}
                        value={field.value}
                        onChange={field.onChange}
                        height={420}
                        placeholder={t('transformations.promptPlaceholder')}
                        className="rounded-md border"
                        textareaId={promptId}
                        name={field.name}
                      />
                    </fieldset>
                  )}
                />
                {errors.prompt && (
                  <p className="text-sm text-red-600 mt-1">{errors.prompt.message}</p>
                )}
                 <p className="text-xs text-muted-foreground mt-3">
                   {t('transformations.promptHint')}
                 </p>
              </div>
            </>
          )}

          <div className="border-t px-6 py-4 flex justify-end gap-2">
             <Button type="button" variant="outline" onClick={handleClose}>
               {t('common.cancel')}
             </Button>
              <Button type="submit" disabled={isSaving || isMissing}>
                {isSaving
                  ? isEditing ? `${t('common.saving')}...` : `${t('common.creating')}...`
                  : isEditing
                    ? t('common.editTransformation')
                    : t('transformations.createNew')}
              </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  )
}
