# syntax=docker/dockerfile:1.7
# Multi-stage build for the open-notebook Next.js frontend.
# Produces a minimal runtime image using Next.js standalone output.

# ── deps ───────────────────────────────────────────────────────────────────
FROM node:24-alpine AS deps
WORKDIR /app
RUN apk add --no-cache libc6-compat
COPY package.json package-lock.json* ./
RUN npm ci --no-audit --no-fund

# ── builder ────────────────────────────────────────────────────────────────
FROM node:24-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
# Next.js writes the proxy target into the build; setting it at run time does nothing.
# The default is the api service of docker-compose.yml.
ARG INTERNAL_API_URL=http://api:8000/on
ENV NEXT_TELEMETRY_DISABLED=1 INTERNAL_API_URL=$INTERNAL_API_URL
RUN npm run build

# ── runner ─────────────────────────────────────────────────────────────────
FROM node:24-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000 HOSTNAME=0.0.0.0
# Milliseconds; longer than nginx keeps an idle connection (60 s).
ENV KEEP_ALIVE_TIMEOUT=75000

RUN addgroup -g 1001 -S nodejs && adduser -S -u 1001 -G nodejs nextjs

# next.config.ts has `output: "standalone"` so this layout is correct
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
COPY --from=builder --chown=nextjs:nodejs /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/forwarded-for.js ./

USER nextjs
EXPOSE 3000
CMD ["node", "-r", "./forwarded-for.js", "server.js"]
