// The public declarations typecheck in a strict consumer with Node-only libs and with DOM libs (SPEC.md sections 9
// and 11): a fresh `vp pack` writes them, and `tsc` compiles one app against them with `skipLibCheck: false`.

import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

const repo = fileURLToPath(new URL('..', import.meta.url))
const work = mkdtempSync(join(tmpdir(), 'gpu-engine-types-'))
const engine = join(work, 'node_modules/gpu-engine')

/** An app that uses the runtime entry the way a model package's shipped entry and an app do. */
const app = `import { defineEval, defineModel, features as f, heads as h, layers as l, loadModel, replaceTable, sealed } from 'gpu-engine'
import type { GpuDevice, GpuEntryPoint, LoadOptions, ModelOutput, RunCode, RunResult, TableRow } from 'gpu-engine'

const model = defineModel({
  name: 'demo',
  input: f.tokens({ max: 8, rows: [f.shape(), f.hash({ buckets: 64, k: 2 })] }),
  net: [l.embed({ size: 8 }), l.dense({ size: 8, activation: 'relu' })],
  head: h.tag({ labels: ['item', 'other'] }),
  budgets: { brotliBytes: 4_000, macsPerToken: 1_000 },
})

export const evaluation = defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
  train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.1, warmup: 0, budgetSeconds: 1 },
  decode: (tags, input) => ({ items: tags.filter((tag) => tag === 'item').length, input }),
  metric: (pred, gold) => (pred.items === gold.items ? 1 : 0),
  baselines: { none: (input) => ({ items: 0, input }) },
  gate: { floors: 'promoted', noise: 0 },
  parity: { tolerance: 0.001 },
})

const entry: GpuEntryPoint = { requestAdapter: async () => null }
const options: LoadOptions<typeof model> = { backend: 'auto', definition: model, gpu: entry }
const device: GpuDevice = { queue: {}, lost: new Promise(() => {}) }
export const shared: LoadOptions<typeof model> = { backend: 'webgpu', device }

export async function first(weights: Uint8Array): Promise<RunResult<ModelOutput<typeof model>>> {
  const loaded = await loadModel(weights, options)
  const result = await loaded.run('two pens')
  const [error] = result
  if (error) {
    const code: RunCode = error.code
    return [{ ...error, code }, undefined]
  }
  await loaded.destroy()
  return result
}

const search = defineModel({ ...model, name: 'search', head: h.retrieve({ size: 8 }) })

export async function replace(weights: Uint8Array): Promise<'open' | 'save' | undefined> {
  const loaded = await loadModel(weights, {
    backend: 'cpu',
    definition: search,
    table: [
      { id: 'open', text: 'open a file' },
      { id: 'save', text: 'save it' },
    ],
  })
  await replaceTable(loaded, [{ id: 'save', text: 'store it' }])
  // @ts-expect-error an id outside the model's ids would make the ranking's type false
  await replaceTable(loaded, [{ id: 'close', text: 'close it' }])
  const rows: TableRow[] = [{ id: 'close', text: 'close it' }]
  // @ts-expect-error so would ids typed string
  await replaceTable(loaded, rows)
  const open = await loadModel(weights, { backend: 'cpu', definition: search, table: rows })
  const [error]: RunResult<undefined> = await replaceTable(open, [{ id: 'other', text: 'other' }])
  if (error) return undefined
  const [, ranking] = await loaded.run('save')
  return ranking?.[0]?.id
}
`

/**
 * Code an app wrote before `replaceTable` existed. It MUST compile unchanged: `Model` gained no member, so an object
 * that implements it still does, and a model of narrow ids still assigns to one of wider ids.
 */
const earlier = `import { defineModel, features as f, heads as h, layers as l, loadModel } from 'gpu-engine'
import type { Model, ModelDefinition, RetrieveMatch } from 'gpu-engine'

const search = defineModel({
  name: 'search',
  input: f.tokens({ max: 8, rows: [f.shape()] }),
  net: [l.embed({ size: 8 })],
  head: h.retrieve({ size: 8 }),
  budgets: { brotliBytes: 4_000, macsPerToken: 1_000 },
})
type Search = typeof search

const table = [{ id: 'open', text: 'open a file' }, { id: 'save', text: 'save it' }] as const
export const narrow = (weights: Uint8Array): Promise<Model<Search, 'open' | 'save'>> =>
  loadModel(weights, { backend: 'cpu', definition: search, table })
export const widen = (model: Model<Search, 'open' | 'save'>): Model<Search> => model
export const wider = (model: Model<Search, 'open'>): Model<Search, 'open' | 'save'> => model
export const ranked = (models: Model<Search>[], model: Model<Search, 'open'>): number => models.push(model)
export const pending = (model: Promise<Model<Search, 'open'>>): Promise<Model<Search>> => model
export const holder = (held: { model: Model<Search, 'open'> }): { model: Model<Search> } => held

export const fake: Model<Search, 'open'> = {
  run: async () => [undefined, [{ id: 'open', score: 1 }]],
  inspect: () => ({ backend: 'cpu', reason: 'a test double', bytes: 0, macs: 0 }),
  destroy: async () => {},
}
export const logged = <D extends ModelDefinition, Id extends string>(model: Model<D, Id>): Model<D, Id> => ({
  run: (input) => model.run(input),
  inspect: () => model.inspect(),
  destroy: () => model.destroy(),
})
export class Swappable implements Model<Search> {
  constructor(private current: Model<Search>) {}
  swap(next: Model<Search, 'open'>): void {
    this.current = next
  }
  run(input: Parameters<Model['run']>[0]): ReturnType<Model<Search>['run']> {
    return this.current.run(input)
  }
  inspect(): ReturnType<Model['inspect']> {
    return this.current.inspect()
  }
  destroy(): Promise<void> {
    return this.current.destroy()
  }
}

type Same<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false
export const members: Same<keyof Model, 'run' | 'inspect' | 'destroy'> = true
export const ids: Same<Awaited<ReturnType<Model<Search, 'open'>['run']>>[1], RetrieveMatch<'open'>[] | undefined> = true
`

/** A Node script that uses the harness entry, as the docs do for `plan`, `train` and the command runners. */
const script = `import { plan, runParity } from 'gpu-engine/harness'
import type { CanonicalDefinition, CommandContext, ModelPlan } from 'gpu-engine/harness'

export const sized = (definition: CanonicalDefinition): ModelPlan => plan(definition)
export const parity = (ctx: CommandContext): Promise<number> => runParity(ctx)
`

function compile(
  lib: readonly string[],
  file = 'app.ts',
  types: readonly string[] = [],
): { status: number | null; output: string } {
  const name = `tsconfig.${file}.${lib.join('-')}.json`
  const config = {
    compilerOptions: {
      target: 'es2023',
      lib,
      types,
      module: 'nodenext',
      moduleResolution: 'nodenext',
      strict: true,
      skipLibCheck: false,
      noEmit: true,
    },
    files: [file],
  }
  writeFileSync(join(work, name), JSON.stringify(config))
  const result = spawnSync(join(repo, 'node_modules/.bin/tsc'), ['-p', name], { cwd: work, encoding: 'utf8' })
  return { status: result.status, output: `${result.stdout}${result.stderr}` }
}

beforeAll(() => {
  mkdirSync(engine, { recursive: true })
  const built = spawnSync(join(repo, 'node_modules/.bin/vp'), ['pack', '--out-dir', join(engine, 'dist')], {
    cwd: repo,
    encoding: 'utf8',
  })
  expect(built.status, `${built.stdout}${built.stderr}`).toBe(0)
  const manifest: { readonly exports: unknown } = JSON.parse(readFileSync(join(repo, 'package.json'), 'utf8'))
  writeFileSync(
    join(engine, 'package.json'),
    JSON.stringify({ name: 'gpu-engine', type: 'module', exports: manifest.exports }),
  )
  writeFileSync(join(work, 'package.json'), JSON.stringify({ name: 'app', private: true, type: 'module' }))
  writeFileSync(join(work, 'app.ts'), app)
  writeFileSync(join(work, 'script.ts'), script)
  writeFileSync(join(work, 'earlier.ts'), earlier)
  // The harness declarations import valibot and name Node types, as an installed consumer resolves them.
  mkdirSync(join(work, 'node_modules/@types'))
  symlinkSync(join(repo, 'node_modules/valibot'), join(work, 'node_modules/valibot'))
  symlinkSync(join(repo, 'node_modules/@types/node'), join(work, 'node_modules/@types/node'))
}, 120_000)

afterAll(() => {
  rmSync(work, { recursive: true, force: true })
})

describe('the public declarations', () => {
  it('compile an app written before replaceTable: Model has the same members and widens the same way', () => {
    const { status, output } = compile(['es2023'], 'earlier.ts')
    expect(output).toBe('')
    expect(status).toBe(0)
  }, 60_000)

  it('typecheck in a strict app with Node-only libs: no WebGPU or DOM type is named', () => {
    const { status, output } = compile(['es2023'])
    expect(output).toBe('')
    expect(status).toBe(0)
  }, 60_000)

  it('typecheck in a strict app with DOM libs', () => {
    const { status, output } = compile(['es2023', 'dom'])
    expect(output).toBe('')
    expect(status).toBe(0)
  }, 60_000)

  it('typecheck the harness entry in a strict Node script: Node types, no WebGPU or DOM type', () => {
    const { status, output } = compile(['es2023'], 'script.ts', ['node'])
    expect(output).toBe('')
    expect(status).toBe(0)
  }, 60_000)

  it('export only the runtime and authoring types; the harness types come from gpu-engine/harness', () => {
    const index = readFileSync(join(engine, 'dist/index.d.mts'), 'utf8')
    const exported = /export \{([^}]*)\};\s*$/u.exec(index)?.[1] ?? ''
    for (const harnessType of ['Project', 'TriesRow', 'ParityFile', 'Report', 'CommandContext', 'ModelPlan']) {
      expect(exported).not.toMatch(new RegExp(`\\btype ${harnessType}\\b`, 'u'))
    }
    expect(exported).toMatch(/\btype GpuEntryPoint\b/u)
    expect(exported).toMatch(/\btype GpuDevice\b/u)
    const harness = readFileSync(join(engine, 'dist/harness.d.mts'), 'utf8')
    expect(harness).toMatch(/\bProject\b/u)
  })
})
