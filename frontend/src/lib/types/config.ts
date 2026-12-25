/**
 * Backend configuration response from Python API /api/config endpoint.
 * Note: apiUrl is determined by the Next.js runtime-config endpoint,
 * not returned by the Python backend.
 */
export interface BackendConfigResponse {
  version: string
}

/**
 * Complete application configuration used by the frontend.
 * This is constructed from the backend response + runtime-config.
 */
export interface AppConfig {
  apiUrl: string
  version: string
  buildTime: string
}

/**
 * Connection error state
 */
export interface ConnectionError {
  details?: {
    message?: string
    technicalMessage?: string
    stack?: string
    attemptedUrl?: string
  }
}
