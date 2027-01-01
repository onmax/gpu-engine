import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite-plus'
import { configDefaults } from 'vite-plus/test/config'
import { wgslMinifyPlugin } from './scripts/minify-wgsl.ts'

// Vite+ (`vp`) reads this file for format, lint, pack, test and tasks.
export default defineConfig({
  fmt: {
    semi: false,
    singleQuote: true,
    printWidth: 120,
    // Nitro reads the site's Worker config with a JSON parser that rejects trailing commas.
    overrides: [{ files: ['docs/wrangler.jsonc'], options: { trailingComma: 'none' } }],
  },
  lint: {
    plugins: ['eslint', 'typescript', 'unicorn', 'oxc', 'import', 'jsdoc', 'node', 'promise'],
    categories: { correctness: 'error', suspicious: 'error' },
    options: { typeAware: true, typeCheck: true },
    // The docs site is a Nuxt app whose types come from its own build (`.nuxt/`), so the library's type-aware lint
    // cannot check it. The site's own `pnpm typecheck`, `pnpm test` and `pnpm build` do.
    ignorePatterns: ['docs/**'],
  },
  pack: {
    // Named entries: the runtime, the Node harness, the CLI executable (its source keeps the shebang) and one per
    // package in models/, which ships as the subpath of its name (SPEC.md section 12, Models).
    entry: {
      index: 'src/index.ts',
      harness: 'src/harness/index.ts',
      cli: 'src/cli/bin.ts',
      'month-range': 'models/month-range/src/index.ts',
    },
    format: ['esm'],
    dts: true,
    // Every shipped model bundles the runtime from this dist, so it is minified here once (SPEC.md section 6, Build).
    minify: true,
    plugins: [wgslMinifyPlugin()],
    // The definition builders, their checks and diagnostics, plus `availability`, get chunks of their own. A shipped
    // model imports only `loadModel`, so `gpu-engine build` leaves those chunks out.
    outputOptions: {
      // `gpu-engine build` leaves the retrieve chunk out of a package with another head, and finds it by this file name.
      chunkFileNames: ({ name }) => (name === 'retrieve' ? 'retrieve.mjs' : '[name]-[hash].mjs'),
      codeSplitting: {
        includeDependenciesRecursively: false,
        groups: [
          // Keep the planner wrapper with its diagnostic registry so the load chunk never imports define.
          { name: 'define', test: /src[\\/](?:define|runtime-errors|kit[\\/]plan)\.ts$/ },
          { name: 'availability', test: /src[\\/]runtime[\\/]availability\.ts$/ },
          // What only a retrieve head runs. Its exports are functions (`test/runtime/left-out.test.ts`). `core` is what it
          // shares with the load chunk, so that neither imports the other.
          {
            name: 'retrieve',
            test: /src[\\/](?:heads[\\/]retrieve\.(?:cpu|wgsl)|runtime[\\/](?:shared-rows|table))\.ts$/,
          },
          {
            name: 'core',
            test: /src[\\/](?:load-errors|(?:heads|layers)[\\/]cpu|runtime[\\/](?:adapter|auto)|kit[\\/](?:chars|dispatch|featurize|forward|hash|plan-core|tokenize))\.ts$/,
          },
        ],
      },
    },
  },
  test: {
    include: ['test/**/*.test.ts'],
    // Fixture model packages import 'gpu-engine' the way users do; in tests that is the source.
    alias: [{ find: /^gpu-engine$/, replacement: fileURLToPath(new URL('src/index.ts', import.meta.url)) }],
    // WGSL tests need an adapter; they run only through `pnpm test:gpu` (GPU_ENGINE_GPU=1).
    exclude: process.env.GPU_ENGINE_GPU === '1' ? configDefaults.exclude : [...configDefaults.exclude, 'test/gpu/**'],
    // Harness tests run tsc, pack packages and train models; on a shared machine they pass 5 s.
    testTimeout: 60_000,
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
