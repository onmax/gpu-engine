import { sql } from 'drizzle-orm'
import { defineEventHandler, getRouterParam } from 'nuxt/server'
import { useDatabase } from 'vite-hub/database'
import { isCopyTarget } from '#shared/copy-clicks'

// The hero's copy buttons send a beacon here. The handler reads only the tab name from the path: no cookie, header or
// body, so the count holds nothing about the visitor (SPEC section 12, Docs site).
export default defineEventHandler(async (event) => {
  const target = getRouterParam(event, 'target')
  if (!isCopyTarget(target)) return new Response(null, { status: 404 })
  const { db, schema } = useDatabase('default')
  await db
    .insert(schema.copyClicks)
    .values({ target, count: 1 })
    .onConflictDoUpdate({ target: schema.copyClicks.target, set: { count: sql`${schema.copyClicks.count} + 1` } })
  return new Response(null, { status: 204 })
})
