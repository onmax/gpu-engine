// The built packages of examples/tag and examples/retrieve, for the browser demo's tests: each example's src/index.ts
// bundled into one module with the bundler of `gpu-engine build`, with gpu-engine linked to its source, so the tests
// need no `pnpm build`. The page bundles the `dist/index.mjs` that `gpu-engine build` writes from the same files.

import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { DemoBackend, ShippedEntry } from '../../examples/browser-demo/src/demo.ts'
import { bundle } from '../../src/harness/build.ts'
import { diagnostic } from '../../src/runtime-errors.ts'

const repo = join(import.meta.dirname, '../..')

function isEntry(value: unknown): value is ShippedEntry {
  return typeof value === 'object' && value !== null && typeof Reflect.get(value, 'load') === 'function'
}

async function builtEntry(dir: string, example: string): Promise<ShippedEntry> {
  const root = join(dir, example)
  const engine = join(root, 'node_modules/gpu-engine')
  await mkdir(engine, { recursive: true })
  await symlink(join(repo, 'src'), join(engine, 'src'))
  await writeFile(join(engine, 'package.json'), JSON.stringify({ name: 'gpu-engine', exports: './src/index.ts' }))
  await symlink(join(repo, 'examples', example, 'src'), join(root, 'src'))
  const { text } = bundle(join(root, 'src/index.ts'), root)
  await writeFile(join(root, 'index.mjs'), text)
  const built: unknown = await import(pathToFileURL(join(root, 'index.mjs')).href)
  if (!isEntry(built)) throw new Error(`examples/${example}: the built module exports no load`)
  return built
}

type Built = { readonly tag: ShippedEntry; readonly retrieve: ShippedEntry }

let built: Promise<Built> | undefined

/**
 * Bundles both examples into a temporary folder, imports them, and removes the folder. The result is shared by every
 * test in a file (a test file has its own module registry); the entries keep no state between `load` calls.
 */
export function builtExamples(): Promise<Built> {
  return (built ??= bundleExamples())
}

async function bundleExamples(): Promise<Built> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-demo-'))
  try {
    return { tag: await builtEntry(dir, 'tag'), retrieve: await builtEntry(dir, 'retrieve') }
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

/** `entry`, whose models on `backend` return RUN_GPU_FAILED, as on a lost device, from run `after + 1` on. */
export function failsAfter(entry: ShippedEntry, backend: DemoBackend, after: number): ShippedEntry {
  return {
    async load(options) {
      const model = await entry.load(options)
      let runs = 0
      return {
        async run(text) {
          runs++
          if (options.backend !== backend || runs <= after) return model.run(text)
          return [diagnostic('RUN_GPU_FAILED', 'the device was lost'), undefined]
        },
        inspect: () => model.inspect(),
        destroy: () => model.destroy(),
      }
    },
  }
}
