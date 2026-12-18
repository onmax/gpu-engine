// `pnpm examples [id ...]`: trains each example in examples/<id>/ that has a train.ts, and writes its weights.bin and
// example.json, the files the playground (`playground/render.ts`) reads. Each example has `<id>.model.ts` and a
// `train.ts` that exports `title`, `options`, `rows(split, random)` and, for a retrieve head, `table`. Trains with the
// source trainer and checks the weights on the built runtime (`pnpm build` first), the one the playground loads. Fails,
// writing nothing for that example, when the trained weights exceed the model's `budgets.brotliBytes`.

import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { loadModel } from 'gpu-engine'
import type { Example, ModelDefinition, Random, TableRow, TrainOptions } from 'gpu-engine'
import { MANIFEST, modelFingerprint, type ExampleManifest } from '../playground/render.ts'
import { brotliSize } from '../src/harness/gate.ts'
import { encode, toWeightsFile } from '../src/kit/weights.ts'
import { train } from '../src/train/trainer.ts'

interface TrainModule {
  readonly title: string
  readonly options: TrainOptions
  readonly rows: (split: 'train' | 'dev', random: Random) => Example[]
  readonly table?: TableRow[]
}

const root = resolve(import.meta.dirname, '../examples')

/** mulberry32: a small seeded source of uniform numbers in [0, 1). */
function seeded(seed: number): Random {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Share of dev rows whose decoded output equals the gold: every tag, or the gold id ranked first. */
async function devAccuracy(bytes: Uint8Array, dev: readonly Example[], table: TableRow[] | undefined) {
  const model = await loadModel(bytes, { backend: 'cpu', ...(table === undefined ? {} : { table }) })
  let hits = 0
  for (const example of dev) {
    const [error, output] = await model.run(example.input)
    if (error) throw new Error(`${error.code}: ${error.message}`)
    const top = Array.isArray(output) ? output.map((item) => (typeof item === 'object' ? item.id : item)) : [output]
    const gold = Array.isArray(example.gold) ? example.gold : [example.gold]
    const right = table === undefined ? JSON.stringify(top) === JSON.stringify(gold) : top[0] === gold[0]
    if (right) hits++
  }
  return hits / dev.length
}

/** Trains one example and writes its files. False, with nothing written, when the weights are over the Brotli budget. */
async function trainExample(id: string): Promise<boolean> {
  const dir = join(root, id)
  const modelFile = `${id}.model.ts`
  const definition: ModelDefinition = (await import(pathToFileURL(join(dir, modelFile)).href)).default
  const module: TrainModule = await import(pathToFileURL(join(dir, 'train.ts')).href)
  const data = { train: module.rows('train', seeded(1)), dev: module.rows('dev', seeded(2)) }
  const result = await train(definition, { ...data, ...(module.table ? { table: module.table } : {}) }, module.options)
  const bytes = encode(toWeightsFile(result.plan, result.weights))
  const brotli = brotliSize(bytes)
  const budget = definition.budgets.brotliBytes
  if (brotli > budget) {
    process.stderr.write(
      `${id}: weights are ${brotli} Brotli bytes, over budgets.brotliBytes ${budget}; nothing written\n`,
    )
    return false
  }
  writeFileSync(join(dir, 'weights.bin'), bytes)
  const manifest: ExampleManifest = {
    title: module.title,
    model: modelFile,
    input: 'input.txt',
    weights: 'weights.bin',
    ...(module.table ? { table: 'table.jsonl' } : {}),
    trained: modelFingerprint(readFileSync(join(dir, modelFile), 'utf8')),
  }
  writeFileSync(join(dir, MANIFEST), `${JSON.stringify(manifest, null, 2)}\n`)
  const accuracy = await devAccuracy(bytes, data.dev, module.table)
  const seconds = result.seconds.toFixed(1)
  process.stdout.write(
    `${id}: ${bytes.byteLength} bytes, ${brotli} Brotli bytes (budget ${budget}), ${result.steps} steps in ${seconds} s (${result.stoppedBy}), dev accuracy ${accuracy.toFixed(3)}\n`,
  )
  return true
}

const requested = process.argv.slice(2)
const ids =
  requested.length > 0
    ? requested
    : readdirSync(root, { withFileTypes: true })
        .filter((entry) => entry.isDirectory() && existsSync(join(root, entry.name, 'train.ts')))
        .map((entry) => entry.name)
let failed = false
for (const id of ids) if (!(await trainExample(id))) failed = true
if (failed) process.exitCode = 1
