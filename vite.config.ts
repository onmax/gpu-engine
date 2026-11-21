import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite-plus'
import { configDefaults } from 'vite-plus/test/config'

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
    // Named entries: the runtime, the Node harness and the CLI executable (its source keeps the shebang).
    entry: { index: 'src/index.ts', harness: 'src/harness/index.ts', cli: 'src/cli/bin.ts' },
    format: ['esm'],
    dts: true,
  },
  test: {
    include: ['test/**/*.test.ts'],
    // Fixture model packages import 'gpu-engine' the way users do; in tests that is the source.
    alias: [{ find: /^gpu-engine$/, replacement: fileURLToPath(new URL('src/index.ts', import.meta.url)) }],
    // WGSL tests need an adapter; they run only through `pnpm test:gpu` (GPU_ENGINE_GPU=1).
    exclude: process.env.GPU_ENGINE_GPU === '1' ? configDefaults.exclude : [...configDefaults.exclude, 'test/gpu/**'],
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
