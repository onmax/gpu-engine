// Batched parity matches serial fixture-order diagnostics bit for bit, even when WebGPU runs settle out of order,
// across chunk boundaries (0, 1, 31, 32, 33, 127, 128, 129, 600+) and all head kinds.

import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { defineModel, sealed } from '../../src/define.ts'
import { compareParity, type Fixture, type ParitySubject, type WebGpuEntry } from '../../src/harness/parity.ts'
import { plan } from '../../src/kit/plan.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import type { RawLogits } from '../../src/runtime/logits.ts'
import type { EvalDefinition, Head, ModelDefinition, ModelInput, RunResult } from '../../src/types.ts'

type Side = 'cpu' | 'gpu'

interface HookContext {
  readonly side: Side
  readonly input: ModelInput
  readonly callIndex: number
  readonly actual: () => Promise<RunResult<RawLogits>>
}

const { sides, runSpies, destroyed, hookRef } = vi.hoisted(() => ({
  sides: new WeakMap<object, Side>(),
  runSpies: [] as { mock: { calls: unknown[][] } }[],
  destroyed: [] as Side[],
  hookRef: {
    current: undefined as ((ctx: HookContext) => Promise<RunResult<RawLogits>>) | undefined,
  },
}))

vi.mock('../../src/runtime/load.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/runtime/load.ts')>()
  const loadModel: typeof actual.loadModel = async (weights, options) => {
    const side: Side = options.backend === 'webgpu' ? 'gpu' : 'cpu'
    const model = await actual.loadModel(weights, { ...options, backend: 'cpu' })
    sides.set(model, side)
    runSpies.push(vi.spyOn(model, 'run'))
    const originalDestroy = model.destroy.bind(model)
    model.destroy = async () => {
      destroyed.push(side)
      await originalDestroy()
    }
    return model
  }
  return { ...actual, loadModel }
})

vi.mock('../../src/runtime/logits.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/runtime/logits.ts')>()
  let callIndex = 0
  const runLogits: typeof actual.runLogits = async (model, input) => {
    const side = sides.get(model) ?? 'cpu'
    const index = callIndex++
    const runActual = () => actual.runLogits(model, input)
    if (hookRef.current !== undefined) return hookRef.current({ side, input, callIndex: index, actual: runActual })
    return runActual()
  }
  return { ...actual, runLogits }
})

const webgpu: WebGpuEntry = {
  gpu: Reflect.apply(Object, undefined, [
    { requestAdapter: () => Promise.resolve({ info: { vendor: 'test', architecture: '', description: '' } }) },
  ]),
  adapter: 'test',
}

function evaluation(tolerance: number, decode?: EvalDefinition['decode']): EvalDefinition {
  return {
    sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
    data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
    train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.01, warmup: 0.1, budgetSeconds: 1 },
    metric: () => 1,
    ...(decode === undefined ? {} : { decode }),
    baselines: {},
    gate: { floors: 'promoted', noise: 0.05 },
    parity: { tolerance },
  }
}

function makeModel(head: Head): ModelDefinition {
  return defineModel({
    name: `parity-batch-${head.kind}`,
    input: { kind: 'tokens', max: 12, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 32, k: 2 }] },
    net: [
      { kind: 'embed', size: 6 },
      { kind: 'dense', size: 6, activation: 'tanh' },
    ],
    head,
    quant: { kind: 'int6', qatFrom: 0.7 },
    budgets: { brotliBytes: 100_000, macsPerToken: 100_000 },
  })
}

function makeWeights(definition: ModelDefinition, seed = 11): Uint8Array {
  const modelPlan = plan(definition)
  const random = createRandom(seed)
  const raw = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.4)
  const quantized = new Float32Array(modelPlan.size)
  quantizeInto(modelPlan, raw, quantized)
  return encode(toWeightsFile(modelPlan, quantized))
}

function makeFixtures(count: number): Fixture[] {
  return Array.from({ length: count }, (_, index) => ({
    label: `fixture-${index}`,
    input: index === 0 ? '' : `tok${index} word${index % 7}`,
  }))
}

/** Yields `turns` microtasks so earlier fixtures settle after later ones. */
async function delayMicrotasks(turns: number): Promise<void> {
  for (let i = 0; i < turns; i++) await Promise.resolve()
}

function fixtureIndex(input: ModelInput): number {
  const text = typeof input === 'string' ? input : input.text
  if (text === '') return 0
  const match = /^tok(\d+)/u.exec(text)
  return match ? Number(match[1]) : -1
}

function totalRunCalls(): number {
  return runSpies.reduce((sum, spy) => sum + spy.mock.calls.length, 0)
}

afterEach(() => {
  hookRef.current = undefined
  runSpies.length = 0
  destroyed.length = 0
})

describe('batched compareParity', () => {
  it('reuses runLogits without calling model.run and handles 0, 1, 31, 32, 33, 127, 128, 129 and 605 fixtures', async () => {
    const model = makeModel({ kind: 'tag', labels: ['a', 'b', 'c'] })
    const bytes = makeWeights(model)
    const subject: ParitySubject = { model, evaluation: evaluation(1e-3) }

    for (const count of [0, 1, 31, 32, 33, 127, 128, 129, 605]) {
      const fixtures = makeFixtures(count)
      let inFlight = 0
      let maxInFlight = 0
      hookRef.current = async ({ side, input, actual }) => {
        if (side === 'gpu') {
          inFlight += 1
          maxInFlight = Math.max(maxInFlight, inFlight)
          await delayMicrotasks(Math.max(0, 8 - (fixtureIndex(input) % 8)))
          const res = await actual()
          inFlight -= 1
          return res
        }
        return actual()
      }
      runSpies.length = 0
      const result = await compareParity(subject, bytes, fixtures, webgpu)
      expect(result.fixtures, `count=${count}`).toBe(count)
      expect(result.trainerCpuDiffers, `count=${count}`).toBe(0)
      expect(result.maxDifference, `count=${count}`).toBe(0)
      expect(result.decodeDiffers, `count=${count}`).toBe(0)
      expect(result.diagnostics, `count=${count}`).toEqual([])
      expect(totalRunCalls(), `count=${count}`).toBe(0)
      if (count > 1) expect(maxInFlight, `count=${count}`).toBeGreaterThan(1)
    }
  })

  it('reports firstTrainerCpu, firstNonFinite, firstDecode and worst in strict fixture order despite out-of-order GPU settlement', async () => {
    const model = makeModel({ kind: 'pooled', labels: ['x', 'y', 'z'] })
    const bytes = makeWeights(model)
    const fixtures = makeFixtures(200)
    const subject: ParitySubject = { model, evaluation: evaluation(1e-3) }

    // Inject distinct failures across the first batch (indices < 128) and second batch (indices >= 128),
    // with later indices resolving BEFORE earlier indices.
    hookRef.current = async ({ side, input, actual }) => {
      const idx = fixtureIndex(input)
      if (side === 'gpu') await delayMicrotasks(Math.max(0, 200 - idx))
      const [err, raw] = await actual()
      if (err) return [err, undefined]
      const logits = raw.logits.slice()

      // Trainer vs CPU mismatch on fixtures 15 and 5 (fixture 5 must win as firstTrainerCpu).
      if (side === 'cpu' && (idx === 5 || idx === 15)) {
        logits[0] = (logits[0] ?? 0) + 1e-6
      }

      // Non-finite GPU logits on fixtures 20 and 10 (fixture 10 must win as firstNonFinite).
      if (side === 'gpu' && (idx === 10 || idx === 20)) {
        logits[0] = Number.NaN
      }

      // Largest finite difference:
      // - fixture 3: delta 0.004
      // - fixture 40: delta 0.009 (later in batch, larger than fixture 3)
      // - fixture 150: delta 0.009 (exact tie in a later batch; fixture 40 must win tie-breaking!)
      if (side === 'gpu' && idx === 3) logits[0] = (logits[0] ?? 0) + 0.004
      if (side === 'gpu' && idx === 40) logits[0] = (logits[0] ?? 0) + 0.009
      if (side === 'gpu' && idx === 150) logits[0] = (logits[0] ?? 0) + 0.009

      // Decode mismatch on fixtures 140 and 30 (fixture 30 must win as firstDecode).
      if (side === 'gpu' && (idx === 30 || idx === 140)) {
        const best = logits.indexOf(Math.max(...logits))
        logits.fill(-100)
        logits[(best + 1) % logits.length] = 100
      }

      return [undefined, { logits, count: raw.count }]
    }

    const batched = await compareParity(subject, bytes, fixtures, webgpu)

    // Compare against running each fixture one at a time in strict serial order.
    let expectedMaxDiff = 0
    let expectedWorst = 'none'
    let expectedTrainerCpuDiffers = 0
    let expectedFirstTrainerCpu: string | undefined
    let expectedDecodeDiffers = 0
    let expectedFirstDecode: string | undefined
    for (const fixture of fixtures) {
      const single = await compareParity(subject, bytes, [fixture], webgpu)
      expectedTrainerCpuDiffers += single.trainerCpuDiffers
      if (single.trainerCpuDiffers > 0) expectedFirstTrainerCpu ??= fixture.label
      expectedDecodeDiffers += single.decodeDiffers
      if (single.decodeDiffers > 0) expectedFirstDecode ??= fixture.label
      if (single.maxDifference > expectedMaxDiff) {
        expectedMaxDiff = single.maxDifference
        expectedWorst = fixture.label
      }
    }

    expect(batched.trainerCpuDiffers).toBe(expectedTrainerCpuDiffers)
    expect(batched.decodeDiffers).toBe(expectedDecodeDiffers)
    expect(batched.maxDifference).toBe(expectedMaxDiff)
    const messages = batched.diagnostics.map((d) => d.message)
    expect(messages[0]).toContain(`first on ${expectedFirstTrainerCpu}`)
    expect(messages[0]).toContain('first on fixture-5')
    expect(messages[1]).toContain('on 2 of 200 fixtures, first on fixture-10')
    expect(messages[2]).toContain(`on ${expectedWorst}`)
    // Fixture 30 flips decode by ~100, which also becomes the largest diff; verify tie-breaking separately below.
    expect(messages[3]).toContain(`first on ${expectedFirstDecode}`)
    expect(messages[3]).toContain('first on fixture-30')
  })

  it('preserves strict tie-breaking for worst when a later fixture in a batch matches maxDifference', async () => {
    const model = makeModel({ kind: 'pooled', outputs: 2 })
    const bytes = makeWeights(model)
    // Identical input text guarantees identical float32 base logits and therefore an exact float32 diff tie.
    const fixtures: Fixture[] = Array.from({ length: 40 }, (_, index) => ({
      label: `fixture-${index}`,
      input: 'same tie input',
    }))
    const subject: ParitySubject = { model, evaluation: evaluation(1e-3) }

    let gpuIdx = 0
    hookRef.current = async ({ side, actual }) => {
      const idx = side === 'gpu' ? gpuIdx++ : -1
      if (side === 'gpu') await delayMicrotasks(40 - idx)
      const [err, raw] = await actual()
      if (err) return [err, undefined]
      const logits = raw.logits.slice()
      if (side === 'gpu') {
        if (idx === 4) logits[0] = (logits[0] ?? 0) + 0.002
        if (idx === 12) logits[0] = (logits[0] ?? 0) + 0.005
        if (idx === 35) logits[0] = (logits[0] ?? 0) + 0.005
      }
      return [undefined, { logits, count: raw.count }]
    }

    const result = await compareParity(subject, bytes, fixtures, webgpu)
    const tolDiag = result.diagnostics.find((d) => d.message.includes('largest CPU and WGSL logit difference'))
    expect(tolDiag?.message).toContain('on fixture-12')
  })

  it('throws the earliest failing fixture error in fixture order and destroys both models', async () => {
    const model = makeModel({ kind: 'tag', labels: ['a', 'b'] })
    const bytes = makeWeights(model)
    const fixtures = makeFixtures(40)
    const subject: ParitySubject = { model, evaluation: evaluation(1e-3) }

    hookRef.current = async ({ side, input, actual }) => {
      const idx = fixtureIndex(input)
      if (side === 'gpu' && idx === 7) {
        await delayMicrotasks(30)
        return [{ code: 'RUN_GPU_FAILED', message: 'gpu boom', why: 'why', fix: 'fix' }, undefined]
      }
      if (side === 'cpu' && idx === 15) {
        return [{ code: 'RUN_FAILED', message: 'cpu boom', why: 'why', fix: 'fix' }, undefined]
      }
      return actual()
    }

    await expect(compareParity(subject, bytes, fixtures, webgpu)).rejects.toThrow(
      /the WebGPU runtime on fixture-7: gpu boom/u,
    )
    expect(destroyed.toSorted()).toEqual(['cpu', 'gpu'])
  })

  it('decodes retrieve heads directly from logits and catches decode differences', async () => {
    const model = makeModel({ kind: 'retrieve', size: 6 })
    const bytes = makeWeights(model)
    const table = [
      { id: 'r0', text: 'alpha beta' },
      { id: 'r1', text: 'gamma delta' },
      { id: 'r2', text: 'epsilon zeta' },
    ]
    const fixtures = makeFixtures(35)
    const subject: ParitySubject = { model, table, evaluation: evaluation(1e9) }

    hookRef.current = async ({ side, input, actual }) => {
      const idx = fixtureIndex(input)
      if (side === 'gpu') await delayMicrotasks(35 - idx)
      const [err, raw] = await actual()
      if (err) return [err, undefined]
      const logits = raw.logits.slice()
      if (side === 'gpu' && (idx === 10 || idx === 25)) {
        // Reverse the ranking order so decoded output differs while tolerance is huge.
        logits.reverse()
      }
      return [undefined, { logits, count: raw.count }]
    }

    const result = await compareParity(subject, bytes, fixtures, webgpu)
    expect(totalRunCalls()).toBe(0)
    expect(result.decodeDiffers).toBe(2)
    expect(result.diagnostics.map((d) => d.code)).toEqual(['PARITY_DECODE_DIFFERS'])
    expect(result.diagnostics[0]?.message).toContain('on 2 of 35 fixtures, first on fixture-10')
  })
})
