import { integer, sqliteTable, text } from 'drizzle-orm/sqlite-core'
import { defineDatabase } from 'vite-hub/database'

// The site's own table, next to the Auth, CMS and Comments tables that ViteHub adds. One row per hero tab: how many
// times its copy button was clicked. Nothing about the visitor is stored (SPEC section 12, Docs site).
export default defineDatabase({
  schema: {
    copyClicks: sqliteTable('copy_clicks', {
      target: text('target').primaryKey(),
      count: integer('count').notNull(),
    }),
  },
})
