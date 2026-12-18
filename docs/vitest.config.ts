import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  // The same alias as nuxt.config.ts: gpu-engine's playground runner imports the library's root entry.
  resolve: { alias: { 'gpu-engine': fileURLToPath(new URL('../src/index.ts', import.meta.url)) } },
  test: { include: ['test/**/*.test.ts'] },
})
