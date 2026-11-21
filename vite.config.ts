import { defineConfig } from 'vite-plus'

// Vite+ (`vp`) reads this file for format, lint, pack, test and tasks.
export default defineConfig({
  fmt: {
    semi: false,
    singleQuote: true,
    printWidth: 120,
  },
  lint: {
    plugins: ['eslint', 'typescript', 'unicorn', 'oxc', 'import', 'jsdoc', 'node', 'promise'],
    categories: { correctness: 'error', suspicious: 'error' },
    options: { typeAware: true, typeCheck: true },
  },
  pack: {
    entry: ['src/index.ts'],
    format: ['esm'],
    dts: true,
  },
  test: {
    include: ['test/**/*.test.ts'],
  },
  run: {
    tasks: {
      'check:doctor': {
        command: 'vite-doctor . --strict --max-warnings 0 --format text',
        cache: false,
      },
    },
  },
})
