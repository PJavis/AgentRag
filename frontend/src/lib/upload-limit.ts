/** How large one file may be: UPLOAD_MAX_BYTES of the API. The proxies in front of it
 *  (next.config.ts and client_max_body_size in deploy/nginx.conf) let a little more through. */
export const MAX_UPLOAD_MB = 100

export const isTooLarge = (file: File) => file.size > MAX_UPLOAD_MB * 1024 * 1024
