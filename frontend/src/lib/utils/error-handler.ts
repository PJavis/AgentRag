import { isAxiosError } from 'axios'

/**
 * Utility to map backend English error messages to i18n keys.
 */
const ERROR_MAP: Record<string, string> = {
  "Notebook not found": "apiErrors.notebookNotFound",
  "Source not found": "apiErrors.sourceNotFound",
  "Transformation not found": "apiErrors.transformationNotFound",
  "File upload failed": "apiErrors.fileUploadFailed",
  "URL is required for link type": "apiErrors.urlRequired",
  "Content is required for text type": "apiErrors.contentRequired",
  "Invalid source type": "apiErrors.invalidSourceType",
  "Processing failed": "apiErrors.processingFailed",
  "Failed to queue processing": "apiErrors.failedToQueue",
  "sort_by must be 'created' or 'updated'": "apiErrors.invalidSortBy",
  "sort_order must be 'asc' or 'desc'": "apiErrors.invalidSortOrder",
  "Access to file denied": "apiErrors.accessDenied",
  "File not found on server": "apiErrors.fileNotFoundOnServer",
  "Missing authorization": "apiErrors.unauthorized",
  "Invalid password": "apiErrors.invalidPassword",
  "Invalid authorization header format": "apiErrors.unauthorized",
  "Missing authorization header": "apiErrors.unauthorized",
  "No answer generated": "apiErrors.noAnswerGenerated",
  "The search index does not answer, so nothing was deleted": "apiErrors.searchIndexDown",
};

/** What the server gave as the reason. A list of refused fields, or "Request
 * failed with status code 500", is nothing to show to a reader. */
function reasonOf(error: unknown): string | undefined {
  if (typeof error === 'string') return error
  const from = (isAxiosError(error) ? error.response?.data : error) as { detail?: unknown, message?: unknown } | undefined
  const reason = from?.detail ?? from?.message
  return typeof reason === 'string' ? reason : undefined
}

/**
 * The reason in the reader's language, as the server put it when there is no
 * translation, or the text of `fallbackKey` when there is no reason.
 */
export function getApiErrorMessage(
  error: unknown,
  t: (key: string) => string,
  fallbackKey = 'apiErrors.genericError'
): string {
  const reason = reasonOf(error)
  if (!reason) return t(fallbackKey)
  // The start is enough: "File upload failed: ..."
  const known = Object.entries(ERROR_MAP).find(([start]) => reason.startsWith(start))
  return known ? t(known[1]) : reason
}
