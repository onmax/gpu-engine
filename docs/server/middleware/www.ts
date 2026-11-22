import { defineEventHandler, getRequestURL } from 'nuxt/server'

// www.gpu-engine.dev is attached to the Worker too (wrangler.jsonc), and every request on it moves to the same path on
// the apex, where the canonical links point.
export default defineEventHandler((event) => {
  const url = getRequestURL(event)
  if (url.hostname !== 'www.gpu-engine.dev') return
  url.hostname = 'gpu-engine.dev'
  return Response.redirect(url.href, 301)
})
