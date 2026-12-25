'use client'

import dynamic from 'next/dynamic'
import { forwardRef } from 'react'
import { gfm, HARMLESS_ELEMENTS, harmlessAttributes } from '@/lib/utils/markdown'

const MDEditor = dynamic(
  () => import('@uiw/react-md-editor').then((mod) => mod.default),
  { ssr: false }
)

// The preview renders the HTML in a note, and anybody can write one.
const previewOptions = {
  // Added once more by the preview, without options: these stay.
  remarkPlugins: [gfm],
  rehypePlugins: [harmlessAttributes],
  allowedElements: HARMLESS_ELEMENTS,
  unwrapDisallowed: true,
}

export interface MarkdownEditorProps {
  value?: string
  onChange?: (value?: string) => void
  placeholder?: string
  height?: number
  preview?: 'live' | 'edit' | 'preview'
  hideToolbar?: boolean
  textareaId?: string
  name?: string
  className?: string
}

export const MarkdownEditor = forwardRef<HTMLDivElement, MarkdownEditorProps>(
  ({ value = '', onChange, placeholder, height = 300, preview = 'live', hideToolbar = false, className, textareaId, name }, ref) => {
    return (
      <div className={className} ref={ref}>
        <MDEditor
          value={value}
          onChange={onChange}
          preview={preview}
          height={height}
          hideToolbar={hideToolbar}
          previewOptions={previewOptions}
          textareaProps={{
            placeholder: placeholder || 'Enter markdown...',
            id: textareaId,
            name: name,
          }}
          data-color-mode="light"
        />
      </div>
    )
  }
)

MarkdownEditor.displayName = 'MarkdownEditor'