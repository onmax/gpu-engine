// `gpu-engine parity` (SPEC.md section 10): trainer = CPU bitwise, CPU = WGSL within the tolerance and decoded the
// same, on dev and edge fixtures. Tests that need an adapter skip without one, and fail without one when
// GPU_ENGINE_GPU=1.

import { cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'
import { cli } from './cli.ts'
import { defineModel, sealed } from '../../src/define.ts'
import { GpuEngineError } from '../../src/errors.ts'
import {
  compareParity,
  edgeFixtures,
  openWebGpu,
  parityFixtures,
  runParity,
  type Fixture,
  type ParitySubject,
  type WebGpuEntry,
} from '../../src/harness/parity.ts'
import { loadProject } from '../../src/harness/project.ts'
import { parseParity, renderModelCard, parseReport } from '../../src/harness/report.ts'
import { plan } from '../../src/kit/plan.ts'
import { MAX_INT6_SCALE, quantizeInto } from '../../src/kit/quant.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { tokenize } from '../../src/kit/tokenize.ts'
import { softwareAdapter } from '../../src/harness/adapter.ts'
import { adapterName } from '../../src/runtime/adapter.ts'
import { decode, encode, toWeightsFile } from '../../src/kit/weights.ts'
import type { EvalDefinition, Head, ModelDefinition } from '../../src/types.ts'
import tagModel from '../fixtures/project-tag/tag.model.ts'

const repo = join(import.meta.dirname, '../..')
const tagFixture = join(import.meta.dirname, '../fixtures/project-tag')
const retrieveFixture = join(import.meta.dirname, '../fixtures/project-retrieve')
const temps: string[] = []

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-parity-'))
  temps.push(dir)
  return dir
}

/** The adapter, or undefined to skip. GPU_ENGINE_GPU=1 makes a missing adapter fail the file. */
async function adapter(): Promise<WebGpuEntry | undefined> {
  try {
    return await openWebGpu(repo)
  } catch (error) {
    if (process.env.GPU_ENGINE_GPU === '1') throw error
    return undefined
  }
}

const webgpu = await adapter()

/** The adapter inside the suite that runs only when there is one. */
function gpu(): WebGpuEntry {
  if (webgpu === undefined) throw new Error('no WebGPU adapter')
  return webgpu
}

/**
 * An entry point over the real one: each request gets a fresh real adapter, named by the next of `names` in turn, or
 * by its own `info` for `null`. It runs on the real adapter, so a renamed one is the software adapter in disguise.
 */
function relabelled(names: readonly (string | null)[]): GPU {
  let calls = 0
  const requestAdapter = async () => {
    const real = await gpu().gpu.requestAdapter()
    const name = names[calls++ % names.length] ?? null
    if (real === null || name === null) return real
    return { info: { vendor: name }, requestDevice: () => Reflect.apply(Reflect.get(real, 'requestDevice'), real, []) }
  }
  return Reflect.apply(Object, undefined, [{ requestAdapter }])
}

/** `openWebGpu` over `entry`: one request names the adapter, as openWebGpu's does. */
async function opened(entry: GPU): Promise<WebGpuEntry> {
  const found = await entry.requestAdapter()
  if (found === null) throw new Error('no WebGPU adapter')
  return { gpu: entry, adapter: adapterName(found) }
}

function context(dir: string, out: string[], err: string[]) {
  return {
    command: 'parity' as const,
    dir,
    positionals: [],
    flags: {},
    print: (line: string) => out.push(line),
    printError: (line: string) => err.push(line),
  }
}

function codes(diagnostics: readonly { readonly code: string }[]): string[] {
  return diagnostics.map((entry) => entry.code)
}

/** Quantized random weights for `definition`, as a weights file. */
function randomWeights(definition: ModelDefinition, seed = 7): Uint8Array {
  const modelPlan = plan(definition)
  const random = createRandom(seed)
  const raw = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.5)
  const weights = new Float32Array(modelPlan.size)
  quantizeInto(modelPlan, raw, weights)
  return encode(toWeightsFile(modelPlan, weights))
}

/** The same weights file with every tensor scale multiplied by `factor`. */
function scaled(bytes: Uint8Array, factor: number): Uint8Array {
  const file = decode(bytes)
  return encode({ ...file, tensors: file.tensors.map((tensor) => ({ ...tensor, scale: tensor.scale * factor })) })
}

function evaluation(tolerance: number): EvalDefinition {
  return {
    sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
    data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
    train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.01, warmup: 0.1, budgetSeconds: 1 },
    metric: () => 1,
    baselines: {},
    gate: { floors: 'promoted', noise: 0.05 },
    parity: { tolerance },
  }
}

function pooledModel(head: Head): ModelDefinition {
  return defineModel({
    name: 'parity-pooled',
    input: { kind: 'tokens', max: 12, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }] },
    net: [
      { kind: 'embed', size: 8 },
      { kind: 'conv', taps: 3 },
      { kind: 'biScan', size: 4 },
      { kind: 'dense', size: 8, activation: 'tanh' },
    ],
    head,
    quant: { kind: 'int6', qatFrom: 0.7 },
    budgets: { brotliBytes: 100_000, macsPerToken: 100_000 },
  })
}

const texts: Fixture[] = ['can you open the door', 'please send 3 files now', 'The sky is blue.', 'why 42?'].map(
  (input, index) => ({ label: `text ${index + 1}`, input }),
)

describe('parity fixtures', () => {
  it('has the four edge inputs: empty text, one token, exactly max tokens and more than max', () => {
    const counts = edgeFixtures(16).map(
      (fixture) => tokenize(typeof fixture.input === 'string' ? fixture.input : fixture.input.text).length,
    )
    expect(counts).toEqual([0, 1, 16, 19])
  })

  it('takes every dev input and never the test set', async () => {
    const project = await loadProject(join(tagFixture, 'poison'))
    const fixtures = await parityFixtures(project)
    expect(fixtures.filter((fixture) => fixture.label.startsWith('dev ')).length).toBeGreaterThan(0)
    expect(
      fixtures.every((fixture) => fixture.label.startsWith('dev data/dev/') || fixture.label.startsWith('edge')),
    ).toBe(true)
  })
})

describe('PARITY_ADAPTER_MISSING', () => {
  it('names the install fix when `webgpu` does not resolve from the project directory', async () => {
    const dir = await tempDir()
    const error = await openWebGpu(dir).catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(GpuEngineError)
    if (!(error instanceof GpuEngineError)) return
    expect(error.code).toBe('PARITY_ADAPTER_MISSING')
    expect(error.message).toContain('webgpu')
    expect(error.diagnostic.fix).toContain('mesa-vulkan-drivers')
  })
})

describe.skipIf(webgpu === undefined)('parity on the WebGPU adapter', () => {
  let promoted = ''

  beforeAll(async () => {
    promoted = await tempDir()
    await cp(tagFixture, promoted, { recursive: true, filter: (source) => !source.includes('/poison') })
    await mkdir(join(promoted, 'node_modules'))
    await symlink(join(repo, 'node_modules/webgpu'), join(promoted, 'node_modules/webgpu'), 'dir')
    const loop = await cli(promoted, 'loop', '--log', 'parity')
    expect(loop.code, loop.err).toBe(0)
    const promote = await cli(promoted, 'promote')
    expect(promote.code, promote.err).toBe(0)
  }, 120_000)

  it('passes on the promoted fixture, writes parity.json and the model card, and promote --verify still passes', async () => {
    const run = await cli(promoted, 'parity')
    expect(run.code, run.err).toBe(0)
    expect(run.out).toContain('trainer and CPU: identical')
    const parity = parseParity(await readFile(join(promoted, 'parity.json'), 'utf8'))
    expect(parity).not.toBeNull()
    if (parity === null) return
    const report = parseReport(await readFile(join(promoted, 'report.json'), 'utf8'))
    expect(parity).toMatchObject({
      weights: report.weights.sha256,
      adapter: gpu().adapter,
      tolerance: 1e-3,
      trainerCpu: 'identical',
      decodeDiffers: 0,
    })
    const software = softwareAdapter(gpu().adapter)
    if (software === undefined) {
      expect(parity.realGpu).toMatch(/^.+: largest logit difference .+, decoded results differ on 0 of \d+ fixtures$/u)
      expect(parity.realGpu.startsWith(`${gpu().adapter}: `)).toBe(true)
      expect(run.out).toContain(`real GPU: ${parity.realGpu}, real browser: not run`)
    } else {
      expect(parity.realGpu).toBe('not run')
      expect(run.out).toContain(`real GPU: not run (${gpu().adapter} is a ${software}), real browser: not run`)
    }
    expect(parity).not.toHaveProperty('realBrowser')
    expect(parity.fixtures).toBeGreaterThan(4)
    expect(parity.maxDifference).toBeLessThanOrEqual(1e-3)
    const card = await readFile(join(promoted, 'MODEL_CARD.md'), 'utf8')
    expect(card).toBe(renderModelCard(report, parity, tagModel))
    expect(card).toContain(gpu().adapter)
    const verify = await cli(promoted, 'promote', '--verify')
    expect(verify.code, verify.err).toBe(0)
  }, 60_000)

  it('records the result as the real GPU result on an adapter that is not a software one', async () => {
    const copy = await tempDir()
    await cp(promoted, copy, { recursive: true, filter: (source) => !source.includes('node_modules') })
    const hardware = 'Example Vendor ampere Example GPU 9000'
    const out: string[] = []
    const err: string[] = []
    const code = await runParity(context(copy, out, err), async () => opened(relabelled([hardware])))
    expect(code, err.join('\n')).toBe(0)
    const parity = parseParity(await readFile(join(copy, 'parity.json'), 'utf8'))
    expect(parity?.adapter).toBe(hardware)
    expect(parity?.realGpu).toMatch(
      /^Example Vendor ampere Example GPU 9000: largest logit difference .+, decoded results differ on 0 of \d+ fixtures$/u,
    )
    expect(await readFile(join(copy, 'parity.json'), 'utf8')).not.toContain('realBrowser')
    expect(out).toContain(`real GPU: ${parity?.realGpu}, real browser: not run`)
    const card = await readFile(join(copy, 'MODEL_CARD.md'), 'utf8')
    expect(card).toContain(`- Real GPU: ${parity?.realGpu}.`)
    expect(card).not.toContain('software adapter')
  }, 60_000)

  it('names the software adapter it ran on when the entry point named a hardware one first', async () => {
    const copy = await tempDir()
    await cp(promoted, copy, { recursive: true, filter: (source) => !source.includes('node_modules') })
    const hardware = 'Example Vendor ampere Example GPU 9000'
    const out: string[] = []
    const err: string[] = []
    const software = 'llvmpipe (LLVM 20.1.2, 256 bits)'
    // The request that names the adapter finds the hardware one; the comparison's request finds llvmpipe.
    const code = await runParity(context(copy, out, err), async () => opened(relabelled([hardware, software])))
    expect(code, err.join('\n')).toBe(0)
    const parity = parseParity(await readFile(join(copy, 'parity.json'), 'utf8'))
    expect(parity).toMatchObject({ adapter: software, realGpu: 'not run' })
    expect(out.join('\n')).not.toContain(hardware)
    expect(out).toContain(`real GPU: not run (${software} is a software adapter (llvmpipe)), real browser: not run`)
    expect(await readFile(join(copy, 'MODEL_CARD.md'), 'utf8')).not.toContain(hardware)
  }, 60_000)

  it('runs repeated comparisons on one entry point, each on a fresh adapter it names', async () => {
    const project = await loadProject(promoted)
    const bytes = new Uint8Array(await readFile(join(promoted, 'weights/project-tag.bin')))
    const fixtures = edgeFixtures(project.model.input.max)
    const entry = await opened(relabelled(['Example Vendor GPU 9000', null]))
    const results = []
    for (let attempt = 0; attempt < 3; attempt++) results.push(await compareParity(project, bytes, fixtures, entry))
    expect(results.map((result) => result.diagnostics)).toEqual([[], [], []])
    expect(results.map((result) => result.adapter)).toEqual([gpu().adapter, 'Example Vendor GPU 9000', gpu().adapter])
  }, 60_000)

  it('does not rewrite parity.json when only the date would change', async () => {
    const before = await readFile(join(promoted, 'parity.json'), 'utf8')
    const run = await cli(promoted, 'parity')
    expect(run.code, run.err).toBe(0)
    expect(run.out).toContain('parity.json unchanged')
    expect(await readFile(join(promoted, 'parity.json'), 'utf8')).toBe(before)
  }, 60_000)

  it('keeps the bytes of a parity.json written with realBrowser, and the card still says the browser did not run', async () => {
    const path = join(promoted, 'parity.json')
    const old = `${JSON.stringify({ ...JSON.parse(await readFile(path, 'utf8')), realBrowser: 'not run' }, null, 2)}\n`
    await writeFile(path, old)
    const run = await cli(promoted, 'parity')
    expect(run.code, run.err).toBe(0)
    expect(run.out).toContain('parity.json unchanged')
    expect(await readFile(path, 'utf8')).toBe(old)
    expect(await readFile(join(promoted, 'MODEL_CARD.md'), 'utf8')).toContain('- Real browser: not run.')
    const verify = await cli(promoted, 'promote', '--verify')
    expect(verify.code, verify.err).toBe(0)
  }, 60_000)

  it('fails with PARITY_ADAPTER_MISSING when the project cannot resolve `webgpu`', async () => {
    const bare = await tempDir()
    await cp(promoted, bare, { recursive: true, filter: (source) => !source.includes('node_modules') })
    const run = await cli(bare, 'parity')
    expect(run.code).toBe(1)
    expect(run.err).toContain('PARITY_ADAPTER_MISSING')
  }, 60_000)

  it('fails with PARITY_TOLERANCE_EXCEEDED on deliberately perturbed GPU weights', async () => {
    const project = await loadProject(promoted)
    const bytes = new Uint8Array(await readFile(join(promoted, 'weights/project-tag.bin')))
    const fixtures = await parityFixtures(project)
    const clean = await compareParity(project, bytes, fixtures, gpu())
    expect(clean.diagnostics).toEqual([])
    const perturbed = await compareParity(project, bytes, fixtures, gpu(), scaled(bytes, 1.05))
    expect(codes(perturbed.diagnostics)).toContain('PARITY_TOLERANCE_EXCEEDED')
    expect(perturbed.maxDifference).toBeGreaterThan(1e-3)
    expect(perturbed.trainerCpuDiffers).toBe(0)
  }, 60_000)

  it('fails with PARITY_DECODE_DIFFERS when the GPU weights decode to other tags', async () => {
    const project = await loadProject(promoted)
    const bytes = new Uint8Array(await readFile(join(promoted, 'weights/project-tag.bin')))
    const file = decode(bytes)
    // The tag head's bias is the last tensor: push every token to the last label.
    const bias = file.tensors.length - 1
    const forced = encode({
      ...file,
      tensors: file.tensors.map((tensor, index) =>
        index === bias
          ? {
              ...tensor,
              scale: 10,
              values: Int8Array.from(tensor.values, (_, label) => (label === tensor.values.length - 1 ? 31 : 0)),
            }
          : tensor,
      ),
    })
    const loose: ParitySubject = { ...project, evaluation: { ...project.evaluation, parity: { tolerance: 1e9 } } }
    const result = await compareParity(loose, bytes, await parityFixtures(project), gpu(), forced)
    expect(codes(result.diagnostics)).toEqual(['PARITY_DECODE_DIFFERS'])
    expect(result.decodeDiffers).toBeGreaterThan(0)
  }, 60_000)

  it('fails on non-finite logits', async () => {
    const definition = pooledModel({ kind: 'pooled', outputs: 2 })
    const file = decode(randomWeights(definition))
    // Every weight dequantizes to 31 times the largest int6 scale, a finite 3.4e38, so the sums overflow and no output
    // is finite.
    const huge = encode({
      ...file,
      tensors: file.tensors.map((tensor) => ({
        ...tensor,
        scale: MAX_INT6_SCALE,
        values: tensor.values.map(() => 31),
      })),
    })
    const result = await compareParity({ model: definition, evaluation: evaluation(1e-3) }, huge, texts, gpu())
    expect(result.diagnostics.map((item) => item.message).join('\n')).toContain('not finite')
  }, 60_000)

  it('passes on a pooled class head and a pooled values head', async () => {
    for (const head of [
      { kind: 'pooled', labels: ['question', 'request', 'statement'] },
      { kind: 'pooled', outputs: 3 },
    ] as const) {
      const definition = pooledModel(head)
      const fixtures = [...texts, ...edgeFixtures(definition.input.max)]
      const result = await compareParity(
        { model: definition, evaluation: evaluation(1e-3) },
        randomWeights(definition),
        fixtures,
        gpu(),
      )
      expect(result.diagnostics, head.kind).toEqual([])
      expect(result.fixtures).toBe(8)
    }
  }, 60_000)

  it('passes on a retrieve head, comparing its scores against the table', async () => {
    const project = await loadProject(retrieveFixture)
    const table = project.table ?? []
    expect(table.length).toBeGreaterThan(3)
    const fixtures = [
      ...table.map((row, index) => ({ label: `table row ${index + 1}`, input: row.text })),
      ...texts,
      ...edgeFixtures(project.model.input.max),
    ]
    const bytes = randomWeights(project.model)
    const result = await compareParity(project, bytes, fixtures, gpu())
    expect(result.diagnostics).toEqual([])
    const perturbed = await compareParity(project, bytes, fixtures, gpu(), scaled(bytes, 1.05))
    expect(codes(perturbed.diagnostics)).toContain('PARITY_TOLERANCE_EXCEEDED')
  }, 60_000)

  it('batches WebGPU submits on 600+ fixtures and matches serial maxDifference bit for bit', async () => {
    const project = await loadProject(promoted)
    const bytes = new Uint8Array(await readFile(join(promoted, 'weights/project-tag.bin')))
    const base = await parityFixtures(project)
    const fixtures: Fixture[] = Array.from({ length: 610 }, (_, index) => {
      const source = base[index % base.length]!
      return { label: `batch-${index}`, input: source.input }
    })

    let submits = 0
    const countingEntry: GPU = Reflect.apply(Object, undefined, [
      {
        async requestAdapter() {
          const real = await gpu().gpu.requestAdapter()
          if (real === null) return null
          return {
            info: Reflect.get(real, 'info'),
            async requestDevice(...args: unknown[]) {
              const device: GPUDevice = await Reflect.apply(Reflect.get(real, 'requestDevice'), real, args)
              const originalSubmit = device.queue.submit.bind(device.queue)
              device.queue.submit = (buffers) => {
                submits += 1
                originalSubmit(buffers)
              }
              return device
            },
          }
        },
      },
    ])
    const batched = await compareParity(project, bytes, fixtures, { gpu: countingEntry, adapter: gpu().adapter })
    expect(batched.diagnostics).toEqual([])
    expect(batched.fixtures).toBe(610)
    expect(submits).toBeLessThan(100)

    // Compare against running each unique base fixture alone: maxDifference must match bit for bit.
    let serialMax = 0
    for (const fixture of base) {
      const single = await compareParity(project, bytes, [fixture], gpu())
      if (single.maxDifference > serialMax) serialMax = single.maxDifference
    }
    expect(batched.maxDifference).toBe(serialMax)
  }, 60_000)
})
