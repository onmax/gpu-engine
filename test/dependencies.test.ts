// SPEC.md section 11: nothing reachable from `gpu-engine` (src/index.ts) imports a `node:` module or another package.
// That code is bundled into every shipped model; the harness, the trainer and the CLI may use `dependencies`.

import { existsSync, readFileSync } from 'node:fs'
import { dirname, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vite-plus/test'
import { runtimeSpecifiers } from '../scripts/runtime-imports.ts'

const root = fileURLToPath(new URL('..', import.meta.url))
const src = resolve(root, 'src')

interface Graph {
  readonly files: readonly string[]
  readonly outside: readonly string[]
}

function runtimeGraph(entry: string): Graph {
  const seen = new Set<string>()
  const outside: string[] = []
  const stack = [entry]
  for (let file = stack.pop(); file !== undefined; file = stack.pop()) {
    if (seen.has(file)) continue
    seen.add(file)
    for (const specifier of runtimeSpecifiers(file, readFileSync(file, 'utf8'))) {
      const target = resolve(dirname(file), specifier)
      const local = specifier.startsWith('./') || specifier.startsWith('../')
      const inside = local && target.startsWith(src + sep) && existsSync(target)
      if (inside) stack.push(target)
      else outside.push(`${relative(root, file)} imports ${specifier}`)
    }
  }
  return { files: [...seen].map((file) => relative(src, file).split(sep).join('/')).toSorted(), outside }
}

describe('runtime imports', () => {
  it.each(['import(specifier)', 'require(specifier)', 'import(`./${name}.ts`)'])('rejects %s', (call) => {
    expect(() => runtimeSpecifiers('sample.ts', call)).toThrow('sample.ts:1:1 uses a non-literal module specifier')
  })

  it('finds every import that loads a module at run time and skips the erased ones', () => {
    const sample = [
      "import type { A } from 'erased-a'",
      "import { type B } from 'kept-b'",
      "import c from 'kept-c'",
      "import 'kept-d'",
      "export type { E } from 'erased-e'",
      "export type * from 'erased-f'",
      "export { g } from 'kept-g'",
      "export * from 'kept-h'",
      "const i = await import('kept-i')",
      "const j = require('kept-j')",
      "import k = require('kept-k')",
      "type L = import('erased-l').L",
    ].join('\n')
    expect(runtimeSpecifiers('sample.ts', sample).toSorted()).toEqual(
      ['kept-b', 'kept-c', 'kept-d', 'kept-g', 'kept-h', 'kept-i', 'kept-j', 'kept-k'].toSorted(),
    )
  })

  it('reach only relative files inside src/ from src/index.ts', () => {
    const graph = runtimeGraph(resolve(src, 'index.ts'))
    expect(graph.outside).toEqual([])
    expect(graph.files).toContain('runtime/load.ts')
  })

  it('carry the run-time diagnostics only, not the full registry', () => {
    const { files } = runtimeGraph(resolve(src, 'index.ts'))
    expect(files).toContain('runtime-errors.ts')
    expect(files).not.toContain('errors.ts')
  })

  it('leave the definition checks and the harness-only code out of what `loadModel` reaches', () => {
    const { files } = runtimeGraph(resolve(src, 'runtime/load.ts'))
    expect(files).toContain('runtime/webgpu.ts')
    for (const file of [
      'define.ts',
      'runtime-errors.ts',
      'runtime/availability.ts',
      'runtime/logits.ts',
      'heads/retrieve.gold.ts',
      'kit/quant.ts',
      'kit/weights.ts',
    ]) {
      expect(files).not.toContain(file)
    }
  })
})

describe('package.json', () => {
  it('needs Node 24 or later', () => {
    const manifest: unknown = JSON.parse(readFileSync(resolve(root, 'package.json'), 'utf8'))
    expect(manifest).toMatchObject({ engines: { node: '>=24' } })
  })
})
