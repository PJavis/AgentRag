'use client'

import { useState, useRef, useEffect } from 'react'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { LoaderIcon, CheckCircleIcon, XCircleIcon } from 'lucide-react'
import { toast } from 'sonner'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { WizardContainer, WizardStep } from '@/components/ui/wizard-container'
import { SourceTypeStep } from './steps/SourceTypeStep'
import { NotebooksStep } from './steps/NotebooksStep'
import { useNotebooks } from '@/lib/hooks/use-notebooks'
import { useCreateSource } from '@/lib/hooks/use-sources'
import { CreateSourceRequest } from '@/lib/types/api'
import { useTranslation } from '@/lib/hooks/use-translation'
import { isTooLarge } from '@/lib/upload-limit'
import { getApiErrorMessage } from '@/lib/utils/error-handler'

const MAX_BATCH_SIZE = 50

const createSourceSchema = z.object({
  type: z.enum(['upload', 'text']),
  title: z.string().optional(),
  content: z.string().optional(),
  file: z.any().optional(),
}).refine((data) => {
  if (data.type === 'text') {
    return !!data.content && data.content.trim() !== ''
  }
  if (data.type === 'upload') {
    if (data.file instanceof FileList) {
      return data.file.length > 0
    }
    return !!data.file
  }
  return true
}, {
  message: 'Please provide the required content for the selected source type',
  path: ['type'],
}).refine((data) => {
  // Make title mandatory for text sources
  if (data.type === 'text') {
    return !!data.title && data.title.trim() !== ''
  }
  return true
}, {
  message: 'Title is required for text sources',
  path: ['title'],
})

type CreateSourceFormData = z.infer<typeof createSourceSchema>

interface AddSourceDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  defaultNotebookId?: string
}

interface ProcessingState {
  message: string
  progress?: number
}

interface BatchProgress {
  total: number
  completed: number
  failed: number
  currentItem?: string
}

export function AddSourceDialog({ 
  open, 
  onOpenChange, 
  defaultNotebookId 
}: AddSourceDialogProps) {
  const { t } = useTranslation()

  const WIZARD_STEPS: readonly WizardStep[] = [
    { number: 1, title: t('sources.addSource'), description: t('sources.processDescription') },
    { number: 2, title: t('navigation.notebooks'), description: t('notebooks.searchPlaceholder') },
  ]

  // Simplified state management
  const [currentStep, setCurrentStep] = useState(1)
  const [processing, setProcessing] = useState(false)
  const [processingStatus, setProcessingStatus] = useState<ProcessingState | null>(null)
  const [selectedNotebooks, setSelectedNotebooks] = useState<string[]>(
    defaultNotebookId ? [defaultNotebookId] : []
  )

  // Batch-specific state
  const [batchProgress, setBatchProgress] = useState<BatchProgress | null>(null)

  // Cleanup timeouts to prevent memory leaks
  const timeoutRef = useRef<NodeJS.Timeout | null>(null)
  // Goes up with every closing: an upload that is still running then must leave
  // alone what is typed in the window when it is opened again.
  const runRef = useRef(0)

  // API hooks
  const createSource = useCreateSource()
  const { data: notebooks = [], isLoading: notebooksLoading } = useNotebooks()

  // Form setup
  const {
    register,
    handleSubmit,
    control,
    watch,
    setValue,
    formState: { errors },
    reset,
  } = useForm<CreateSourceFormData>({
    resolver: zodResolver(createSourceSchema),
  })

  // Cleanup effect
  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current)
      }
    }
  }, [])

  const selectedType = watch('type')
  const watchedContent = watch('content')
  const watchedFile = watch('file')
  const watchedTitle = watch('title')

  const files: File[] = selectedType === 'upload' && watchedFile instanceof FileList ? Array.from(watchedFile) : []
  const isBatchMode = files.length > 1
  // SourceTypeStep names those that are left out.
  const filesToSend = files.filter((file) => !isTooLarge(file))

  // Check for batch size limit
  const isOverLimit = files.length > MAX_BATCH_SIZE

  // Step validation - now reactive with watched values
  const isStepValid = (step: number): boolean => {
    switch (step) {
      case 1:
        if (!selectedType) return false
        // Check batch size limit
        if (isOverLimit) return false
        if (selectedType === 'text') {
          return !!watchedContent && watchedContent.trim() !== '' &&
                 !!watchedTitle && watchedTitle.trim() !== ''
        }
        if (selectedType === 'upload') {
          if (watchedFile instanceof FileList) {
            return filesToSend.length > 0
          }
          return !!watchedFile
        }
        return true
      case 2:
        return true
      default:
        return false
    }
  }

  // Navigation
  const handleNextStep = (e?: React.MouseEvent) => {
    e?.preventDefault()
    e?.stopPropagation()

    if (currentStep < WIZARD_STEPS.length && isStepValid(currentStep)) {
      setCurrentStep(currentStep + 1)
    }
  }

  const handlePrevStep = (e?: React.MouseEvent) => {
    e?.preventDefault()
    e?.stopPropagation()
    if (currentStep > 1) {
      setCurrentStep(currentStep - 1)
    }
  }

  const handleStepClick = (step: number) => {
    if (step <= currentStep || (step === currentStep + 1 && isStepValid(currentStep))) {
      setCurrentStep(step)
    }
  }

  // Selection handlers
  const handleNotebookToggle = (notebookId: string) => {
    const updated = selectedNotebooks.includes(notebookId)
      ? selectedNotebooks.filter(id => id !== notebookId)
      : [...selectedNotebooks, notebookId]
    setSelectedNotebooks(updated)
  }

  // Single source submission
  const submitSingleSource = async (data: CreateSourceFormData): Promise<void> => {
    const file = data.file instanceof FileList ? data.file[0] : data.file
    const createRequest: CreateSourceRequest & { file?: File } = {
      type: data.type,
      notebooks: selectedNotebooks,
      title: data.title,
      ...(data.type === 'text' ? { content: data.content } : { file }),
    }

    await createSource.mutateAsync(createRequest)
  }

  // Batch submission
  const submitBatch = async (run: number): Promise<{ success: number; failed: string[] }> => {
    const results: { success: number; failed: string[] } = { success: 0, failed: [] }
    const progress = (change: Partial<BatchProgress>) => {
      if (run === runRef.current) setBatchProgress(prev => prev ? { ...prev, ...change } : null)
    }

    setBatchProgress({
      total: filesToSend.length,
      completed: 0,
      failed: 0,
    })

    // Process each file sequentially
    for (const file of filesToSend) {
      progress({ currentItem: file.name })

      try {
        const createRequest: CreateSourceRequest & { file: File } = {
          type: 'upload',
          notebooks: selectedNotebooks,
          file,
        }
        await createSource.mutateAsync(createRequest)
        results.success++
      } catch (error) {
        console.error(`Error creating source for ${file.name}:`, error)
        results.failed.push(`${file.name}: ${getApiErrorMessage(error, t, 'sources.failedToAddSource')}`)
      }

      progress({ completed: results.success, failed: results.failed.length })
    }

    return results
  }

  // Form submission
  const onSubmit = async (data: CreateSourceFormData) => {
    const run = runRef.current
    try {
      setProcessing(true)

      if (isBatchMode) {
        // Batch submission
        setProcessingStatus({ message: t('sources.processingFiles') })
        const results = await submitBatch(run)

        // Show summary toast. Which files failed has to be read: it stays until it is closed.
        const failed = results.failed.length
        const which = {
          description: results.failed.join('\n'),
          classNames: { description: 'whitespace-pre-line wrap-anywhere max-h-60 overflow-y-auto' },
          duration: Infinity,
          closeButton: true,
        }
        if (failed === 0) {
          toast.success(t('sources.batchSuccess').replace('{count}', results.success.toString()))
        } else if (results.success === 0) {
          toast.error(t('sources.batchFailed').replace('{count}', failed.toString()), which)
        } else {
          toast.warning(t('sources.batchPartial').replace('{success}', results.success.toString()).replace('{failed}', failed.toString()), which)
        }

        if (run === runRef.current) handleClose()
      } else {
        // Single source submission
        setProcessingStatus({ message: t('sources.submittingSource') })
        await submitSingleSource(data)
        if (run === runRef.current) handleClose()
      }
    } catch (error) {
      console.error('Error creating source:', error)
      if (run !== runRef.current) return
      setProcessingStatus({
        message: t('common.error'),
      })
      timeoutRef.current = setTimeout(() => {
        setProcessing(false)
        setProcessingStatus(null)
        setBatchProgress(null)
      }, 3000)
    }
  }

  // Dialog management
  const handleClose = () => {
    runRef.current++
    // Clear any pending timeouts
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current)
      timeoutRef.current = null
    }

    reset()
    setCurrentStep(1)
    setProcessing(false)
    setProcessingStatus(null)
    setSelectedNotebooks(defaultNotebookId ? [defaultNotebookId] : [])
    setBatchProgress(null)

    onOpenChange(false)
  }

  // Processing view
  if (processing) {
    const progressPercent = batchProgress
      ? Math.round(((batchProgress.completed + batchProgress.failed) / batchProgress.total) * 100)
      : undefined

    return (
      <Dialog open={open} onOpenChange={handleClose}>
        <DialogContent className="sm:max-w-[500px]" showCloseButton={true}>
          <DialogHeader>
            <DialogTitle>
              {batchProgress ? t('sources.processingFiles') : t('sources.statusProcessing')}
            </DialogTitle>
            <DialogDescription>
              {batchProgress
                ? t('sources.processingBatchSources').replace('{count}', batchProgress.total.toString())
                : t('sources.processingSource')
              }
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4 py-4">
            <div className="flex items-center gap-3">
              <LoaderIcon className="h-5 w-5 animate-spin text-primary" />
              <span className="text-sm text-muted-foreground">
                {processingStatus?.message || t('common.processing')}
              </span>
            </div>

            {/* Batch progress */}
            {batchProgress && (
              <>
                <div className="w-full bg-muted rounded-full h-2">
                  <div
                    className="bg-primary h-2 rounded-full transition-all duration-300"
                    style={{ width: `${progressPercent}%` }}
                  />
                </div>

                <div className="flex items-center justify-between text-sm">
                  <div className="flex items-center gap-4">
                    <span className="flex items-center gap-1.5 text-green-600">
                      <CheckCircleIcon className="h-4 w-4" />
                      {batchProgress.completed} {t('common.completed')}
                    </span>
                    {batchProgress.failed > 0 && (
                      <span className="flex items-center gap-1.5 text-destructive">
                        <XCircleIcon className="h-4 w-4" />
                        {batchProgress.failed} {t('common.failed')}
                      </span>
                    )}
                  </div>
                   <span className="text-muted-foreground">
                    {batchProgress.completed + batchProgress.failed} / {batchProgress.total}
                  </span>
                </div>

                {batchProgress.currentItem && (
                  <p className="text-xs text-muted-foreground truncate">
                    {t('common.current')}: {batchProgress.currentItem}
                  </p>
                )}
              </>
            )}

            {/* Single source progress */}
            {!batchProgress && processingStatus?.progress && (
              <div className="w-full bg-muted rounded-full h-2">
                <div
                  className="bg-primary h-2 rounded-full transition-all duration-300"
                  style={{ width: `${processingStatus.progress}%` }}
                />
              </div>
            )}
          </div>
        </DialogContent>
      </Dialog>
    )
  }

  const currentStepValid = isStepValid(currentStep)
  // A long text is not to be lost by a slip; the buttons still close.
  const keepTyped = (e: Event) => {
    if (watchedContent || watchedTitle) e.preventDefault()
  }

  return (
    <Dialog open={open} onOpenChange={handleClose}>
      <DialogContent className="sm:max-w-[700px] p-0" onEscapeKeyDown={keepTyped} onInteractOutside={keepTyped}>
        <DialogHeader className="px-6 pt-6 pb-0">
          <DialogTitle>{t('sources.addNew')}</DialogTitle>
          <DialogDescription>
            {t('sources.processDescription')}
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit(onSubmit)} className="min-w-0">
          <WizardContainer
            currentStep={currentStep}
            steps={WIZARD_STEPS}
            onStepClick={handleStepClick}
            className="border-0"
          >
            {currentStep === 1 && (
              <SourceTypeStep
                // @ts-expect-error - Type inference issue with zod schema
                control={control}
                register={register}
                setValue={setValue}
                // @ts-expect-error - Type inference issue with zod schema
                errors={errors}
              />
            )}
            
            {currentStep === 2 && (
              <NotebooksStep
                notebooks={notebooks}
                selectedNotebooks={selectedNotebooks}
                onToggleNotebook={handleNotebookToggle}
                loading={notebooksLoading}
              />
            )}
            
          </WizardContainer>

          {/* Navigation */}
          <div className="flex justify-between items-center px-6 py-4 border-t border-border bg-muted">
            <Button 
              type="button" 
              variant="outline" 
              onClick={handleClose}
            >
              {t('common.cancel')}
            </Button>

            <div className="flex gap-2">
              {currentStep > 1 && (
                <Button
                  type="button"
                  variant="outline"
                  onClick={handlePrevStep}
                >
                  {t('common.back')}
                </Button>
              )}

              {/* Show Next button before the last step, styled as outline/secondary */}
              {currentStep < WIZARD_STEPS.length && (
                <Button
                  type="button"
                  variant="outline"
                  onClick={(e) => handleNextStep(e)}
                  disabled={!currentStepValid}
                >
                  {t('common.next')}
                </Button>
              )}

              {/* Show Done button on all steps, styled as primary */}
              <Button
                type="submit"
                disabled={!currentStepValid || createSource.isPending}
                className="min-w-[120px]"
              >
                {createSource.isPending ? t('common.adding') : t('common.done')}
              </Button>
            </div>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  )
}
