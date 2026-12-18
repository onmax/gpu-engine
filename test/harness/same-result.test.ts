// Parity compares decoded results value by value, numbers within the tolerance (SPEC.md section 10, step 2). Every
// case runs in both argument orders, since parity's verdict must not depend on which backend is the left side.
// `loadModel` is wrapped so the WebGPU side runs on the CPU: no adapter is needed.

import { runInNewContext } from 'node:vm'
import { describe, expect, it, vi } from 'vite-plus/test'
import { sealed } from '../../src/define.ts'
import { compareParity, type WebGpuEntry } from '../../src/harness/parity.ts'
import { sameResult } from '../../src/harness/same-result.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import type { EvalDefinition, ModelDefinition } from '../../src/types.ts'

vi.mock('../../src/runtime/load.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/runtime/load.ts')>()
  const loadModel: typeof actual.loadModel = (weights, options) =>
    actual.loadModel(weights, { ...options, backend: 'cpu' })
  return { ...actual, loadModel }
})

const tolerance = 1e-3

/** An array of `length` holes: `Array.from` would fill them with `undefined`. */
function holes(length: number): unknown[] {
  const array: unknown[] = []
  array.length = length
  return array
}

/** Whether a pooled values head output, `[bias]` here, is above 0. */
function positive(output: unknown): boolean {
  return Array.isArray(output) && Number(output[0]) > 0
}

function both(a: unknown, b: unknown, within = tolerance): [boolean, boolean] {
  return [sameResult(a, b, within), sameResult(b, a, within)]
}

describe('sameResult', () => {
  it('matches equal results, empty ones included', () => {
    for (const value of [
      [],
      {},
      '',
      null,
      undefined,
      0,
      ['a', 'b'],
      { label: 'x', scores: [0.5, 0.25], nested: { ok: true } },
      Object.assign(Object.create(null), { id: 1 }),
      new Float32Array([0.5, 1]),
      new Date(0),
      new Set(['a']),
      new Map([['a', 1]]),
    ]) {
      expect(both(value, structuredClone(value)), Object.prototype.toString.call(value)).toEqual([true, true])
    }
  })

  it('takes numbers in arrays, typed arrays and plain objects within the tolerance', () => {
    expect(both(0.5, 0.5005)).toEqual([true, true])
    expect(both([0.5, 1], [0.5005, 1])).toEqual([true, true])
    expect(both({ id: 'a', score: 0.5 }, { id: 'a', score: 0.5005 })).toEqual([true, true])
    expect(both([{ score: 0.5 }], [{ score: 0.5005 }])).toEqual([true, true])
    expect(both(new Float32Array([0.5]), new Float32Array([0.5005]))).toEqual([true, true])
    expect(both(0.5, 0.502)).toEqual([false, false])
    expect(both({ score: 0.5 }, { score: 0.502 })).toEqual([false, false])
    expect(both(new Float32Array([0.5]), new Float32Array([0.502]))).toEqual([false, false])
  })

  it('never matches a number that is not finite', () => {
    expect(both(Number.NaN, Number.NaN)).toEqual([false, false])
    expect(both(Infinity, Infinity)).toEqual([false, false])
    expect(both([Infinity], [Infinity])).toEqual([false, false])
  })

  it('compares array and typed array subclasses exactly, not as ordinary containers', () => {
    class DecodedArray extends Array<number> {}
    class DecodedScores extends Float32Array {}
    expect(both(DecodedArray.of(0.5), DecodedArray.of(0.5))).toEqual([true, true])
    expect(both(DecodedArray.of(0.5), DecodedArray.of(0.5005))).toEqual([false, false])
    expect(both(DecodedArray.of(0.5), [0.5])).toEqual([false, false])
    expect(both(new DecodedScores([0.5]), new DecodedScores([0.5]))).toEqual([true, true])
    expect(both(new DecodedScores([0.5]), new DecodedScores([0.5005]))).toEqual([false, false])
    expect(both(new DecodedScores([0.5]), new Float32Array([0.5]))).toEqual([false, false])
    expect(both(runInNewContext('[0.5]'), [0.5005])).toEqual([true, true])
    expect(both(runInNewContext('new Float32Array([0.5])'), new Float32Array([0.5005]))).toEqual([true, true])
  })

  it('reads an array hole as undefined, so a sparse array never matches a filled one', () => {
    expect(0 in holes(1)).toBe(false)
    expect(both(holes(1), ['0'])).toEqual([false, false])
    expect(both(holes(1), [undefined])).toEqual([true, true])
    expect(both(['0', '1'], ['0'])).toEqual([false, false])
  })

  it('compares the keys of plain objects', () => {
    expect(both({ a: 1 }, { b: 1 })).toEqual([false, false])
    expect(both({ a: 1 }, { a: 1, b: 2 })).toEqual([false, false])
    expect(both({ a: undefined }, {})).toEqual([false, false])
    const score = Symbol('score')
    expect(both({ [score]: 1 }, { [score]: 2 })).toEqual([false, false])
    expect(both({ [score]: 0.5 }, { [score]: 0.5005 })).toEqual([true, true])
    const hidden = Object.defineProperty({ b: 2 }, 'a', { value: 1 })
    expect(both({ a: 1 }, hidden)).toEqual([false, false])
  })

  it('handles cycles while comparing numbers and preserves value comparison for shared children', () => {
    const left: unknown[] = []
    const right: unknown[] = []
    left.push({ back: left, score: 0.5 })
    right.push({ back: right, score: 0.5005 })
    expect(both(left, right)).toEqual([true, true])
    expect(both(left, [{ back: right, score: 0.5 }])).toEqual([false, false])
    right[0] = { back: right, score: 0.502 }
    expect(both(left, right)).toEqual([false, false])

    const shared = { score: 0.5 }
    expect(both([shared, shared], [{ score: 0.5 }, { score: 0.5005 }])).toEqual([true, true])
  })

  it('distinguishes cross-realm plain objects from objects with custom prototypes', () => {
    const plain: unknown = runInNewContext('({ score: 0.5 })')
    expect(both(plain, { score: 0.5005 })).toEqual([true, true])
    const prototype = { __proto__: null }
    const custom = (score: number): unknown => Object.assign(Object.create(prototype), { score })
    expect(both(custom(0.5), custom(0.5))).toEqual([true, true])
    expect(both(custom(0.5), custom(0.5005))).toEqual([false, false])
    expect(both(custom(0.5), { score: 0.5 })).toEqual([false, false])
  })

  it('compares DataView bytes when the decoder runs in another realm', () => {
    const views: unknown = runInNewContext('[1, 2].map(n => new DataView(Uint8Array.of(n).buffer))')
    if (!Array.isArray(views)) throw new Error('expected views')
    expect(both(views[0], views[1])).toEqual([false, false])
  })

  it('compares a Date, a Set, a Map and a class instance by content, numbers exactly', () => {
    expect(both(new Date(0), new Date(86_400_000))).toEqual([false, false])
    expect(both(new Set(['0']), new Set(['1']))).toEqual([false, false])
    expect(both(new Map([['a', 1]]), new Map([['a', 2]]))).toEqual([false, false])
    expect(both(new Set([0.5]), new Set([0.5005]))).toEqual([false, false])
    class Result {
      readonly score: number
      constructor(score: number) {
        this.score = score
      }
    }
    expect(both(new Result(0.5), new Result(0.5))).toEqual([true, true])
    expect(both(new Result(0.5), new Result(0.5005))).toEqual([false, false])
  })

  it('never matches values of different kinds, even when neither has enumerable keys', () => {
    const empties: unknown[] = [
      [],
      {},
      new Date(0),
      new Set(),
      new Map(),
      new Float32Array(0),
      new Float64Array(0),
      /x/u,
    ]
    for (const [i, a] of empties.entries()) {
      for (const b of empties.slice(i + 1)) {
        expect(both(a, b), `${Object.prototype.toString.call(a)} ${Object.prototype.toString.call(b)}`).toEqual([
          false,
          false,
        ])
      }
    }
    expect(both(['1'], { 0: '1' })).toEqual([false, false])
    expect(both(1, '1')).toEqual([false, false])
    expect(both(null, undefined)).toEqual([false, false])
    expect(both(new Float32Array([1]), [1])).toEqual([false, false])
  })
})

describe('compareParity on decoded results', () => {
  const definition: ModelDefinition = {
    name: 'decoded-outputs',
    input: { kind: 'tokens', max: 2, rows: [{ kind: 'shape' }] },
    net: [{ kind: 'embed', size: 1 }],
    head: { kind: 'pooled', outputs: 1 },
    budgets: { brotliBytes: 8000, macsPerToken: 500 },
  }
  const modelPlan = plan(definition)
  const gpu: GPU = Reflect.apply(Object, undefined, [
    { requestAdapter: () => Promise.resolve({ info: { description: 'test' } }) },
  ])
  const webgpu: WebGpuEntry = { gpu, adapter: 'test' }

  // Weights whose one output is `bias` on every input.
  function weights(bias: number): Uint8Array {
    const values = new Float32Array(modelPlan.size)
    const tensor = modelPlan.ops.at(-1)?.tensors.at(-1)
    if (tensor === undefined) throw new Error('the plan has no tensor')
    values[tensor.offset] = bias
    return encode(toWeightsFile(modelPlan, values))
  }

  it('reports PARITY_DECODE_DIFFERS for a sparse array, a Date or a Set that decode differently, in either order', async () => {
    const decodes: Record<string, (output: unknown) => unknown> = {
      sparse: (output) => (positive(output) ? ['present'] : holes(1)),
      date: (output) => new Date(positive(output) ? 86_400_000 : 0),
      set: (output) => new Set([positive(output) ? 'present' : 'absent']),
    }
    for (const [label, decode] of Object.entries(decodes)) {
      const evaluation: EvalDefinition = {
        sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
        data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
        train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.01, warmup: 0.1, budgetSeconds: 1 },
        metric: () => 1,
        decode,
        baselines: {},
        gate: { floors: 'promoted', noise: 0.05 },
        parity: { tolerance: 1e-3 },
      }
      const subject = { model: definition, evaluation }
      for (const [cpu, wgsl] of [
        [0, 1e-5],
        [1e-5, 0],
      ] as const) {
        const fixtures = [{ label: 'one input', input: 'one' }]
        const result = await compareParity(subject, weights(cpu), fixtures, webgpu, weights(wgsl))
        expect(result.decodeDiffers, `${label} ${cpu} ${wgsl}`).toBe(1)
        expect(result.diagnostics.map((item) => item.code)).toEqual(['PARITY_DECODE_DIFFERS'])
      }
    }
  })
})
