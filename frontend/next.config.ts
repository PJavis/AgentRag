import type { NextConfig } from "next";
import { MAX_UPLOAD_MB } from "./src/lib/upload-limit";

const nextConfig: NextConfig = {
  // Enable standalone output for optimized Docker deployment
  output: "standalone",

  // With `agentUpgrade` below: `next dev` would write an AGENTS.md into this folder.
  agentRules: false,

  // Experimental features
  // Type assertion needed: proxyClientMaxBodySize is valid in Next.js 15 but types lag behind
  experimental: {
    // Increase proxy body size limit for file uploads (default is 10MB)
    // This allows larger files to be uploaded through the /api/* rewrite proxy to FastAPI.
    // A larger body is cut, and then no answer comes for ten minutes. A little above the
    // limit of the API: the form around a file counts too, and its own 413 gets through.
    proxyClientMaxBodySize: `${MAX_UPLOAD_MB + 10}mb`,
    // Increase rewrite/proxy timeout. Default ~30s is too short for the
    // agent loop (multi-step decide → tool → answer) on local Ollama
    // where each LLM call can take 5–10s. Set to 10 minutes; backend
    // still bounds total work via its own timeouts.
    proxyTimeout: 600_000,
    agentUpgrade: false,
  } as NextConfig['experimental'],

  // API Rewrites: Proxy /api/* requests to FastAPI backend
  // This simplifies reverse proxy configuration - users only need to proxy to port 8502
  // Next.js handles internal routing to the API backend on port 5055
  async rewrites() {
    // INTERNAL_API_URL: Where Next.js server-side should proxy API requests
    // Default: http://localhost:5055 (single-container deployment)
    // Override for multi-container: INTERNAL_API_URL=http://api-service:5055
    const internalApiUrl = process.env.INTERNAL_API_URL || 'http://localhost:5055'

    console.log(`[Next.js Rewrites] Proxying /api/* to ${internalApiUrl}/api/*`)

    // INTERNAL_API_URL points at /on/<adapter root>; strip trailing /on for routes
    // that live above the adapter on the main FastAPI app (admin panel).
    const apiRoot = internalApiUrl.replace(/\/on$/, '')

    return [
      {
        source: '/api/:path*',
        destination: `${internalApiUrl}/api/:path*`,
      },
      // /admin (reasoning inspector) is mounted on the MAIN FastAPI app, not
      // under /on. Proxy so users can hit it from the Next.js origin.
      {
        source: '/admin',
        destination: `${apiRoot}/admin`,
      },
      {
        source: '/admin/:path*',
        destination: `${apiRoot}/admin/:path*`,
      },
    ]
  },
};

export default nextConfig;
