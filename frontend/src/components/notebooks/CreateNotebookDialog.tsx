'use client'

import { useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Label } from '@/components/ui/label'
import { useCreateNotebook } from '@/lib/hooks/use-notebooks'
import { useTranslation } from '@/lib/hooks/use-translation'
import { cn } from '@/lib/utils'

const createNotebookSchema = z.object({
  name: z.string().min(1, 'Name is required'),
  description: z.string().optional(),
})

type CreateNotebookFormData = z.infer<typeof createNotebookSchema>

interface CreateNotebookDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
}

export function CreateNotebookDialog({ open, onOpenChange }: CreateNotebookDialogProps) {
  const { t } = useTranslation()
  const router = useRouter()
  const createNotebook = useCreateNotebook()
  const isCreating = createNotebook.isPending
  const {
    register,
    handleSubmit,
    formState: { errors, isValid },
    reset,
  } = useForm<CreateNotebookFormData>({
    resolver: zodResolver(createNotebookSchema),
    mode: 'onChange',
    defaultValues: {
      name: '',
      description: '',
    },
  })

  const closeDialog = () => onOpenChange(false)

  const onSubmit = (data: CreateNotebookFormData) => {
    createNotebook.mutate(data, {
      // Not called any more after the reset of the mutation, or when the window is gone with its page.
      onSuccess: (created) => {
        closeDialog()
        if (created?.id) {
          router.push(`/notebooks/${created.id}`)
        }
      },
    })
  }

  useEffect(() => {
    if (!open) {
      reset()
    }
  }, [open, reset])

  // A creation that is still on its way when the window closes goes on, but has nothing to do with what comes next:
  // it must not lead away from the page that is open by then, nor close the window when that is open again.
  useEffect(() => createNotebook.reset, [createNotebook.reset, open])

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-[480px]">
        <DialogHeader>
          <DialogTitle>{t('notebooks.createNew')}</DialogTitle>
          <DialogDescription>
            {t('notebooks.createNewDesc')}
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit(onSubmit)} className="space-y-4">
          {/* What is typed while the notebook is being created would not be in it. The fields are read-only, not disabled:
              Enter in the name creates it too, and a disabled field loses the focus. */}
          <div className="space-y-2">
            <Label htmlFor="notebook-name">{t('common.name')} *</Label>
            <Input
              id="notebook-name"
              {...register('name')}
              readOnly={isCreating}
              placeholder={t('notebooks.namePlaceholder')}
              autoComplete="off"
            />
            {errors.name && (
              <p className="text-sm text-destructive">{errors.name.message}</p>
            )}
          </div>

          <div className="space-y-2">
            <Label htmlFor="notebook-description">{t('common.description')}</Label>
            <Textarea
              id="notebook-description"
              {...register('description')}
              readOnly={isCreating}
              placeholder={t('notebooks.descPlaceholder')}
              rows={4}
            />
          </div>

          <DialogFooter className="gap-2 sm:gap-0">
            <Button type="button" variant="outline" onClick={closeDialog}>
              {t('common.cancel')}
            </Button>
            {/* A second click must not hit Cancel, which closes the window. Both labels take their room: if the button got
                narrower, Cancel would move to where Create was pressed. And the button takes clicks also while it is off,
                or the browser gives a tap near its edge to Cancel. It must not change its colour under the mouse then.
                It is off as soon as the window closes, or a click that ends in that moment sends the empty form. */}
            <Button
              type="submit"
              disabled={!open || !isValid || isCreating}
              className="grid disabled:pointer-events-auto disabled:hover:bg-primary"
            >
              <span className={cn('[grid-area:1/1]', isCreating && 'invisible')}>{t('notebooks.createNew')}</span>
              <span className={cn('[grid-area:1/1]', !isCreating && 'invisible')}>{t('common.creating')}</span>
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
