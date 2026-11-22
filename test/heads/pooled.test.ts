import { describe, expect, expectTypeOf, it } from 'vite-plus/test'
import { defineModel, features as f, int6, layers as l } from '../../src/define.ts'
import { GpuEngineError } from '../../src/errors.ts'
import { pooled } from '../../src/heads/pooled.ts'
import { pooledTrain } from '../../src/heads/pooled.train.ts'
import { loadModel, type RunResult } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { train } from '../../src/train/trainer.ts'
import type { Example, ModelPlan, PooledClassHead, PooledValuesHead, TrainOptions } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'

const classHead: PooledClassHead = { kind: 'pooled', labels: ['question', 'request', 'statement'] }
const valuesHead: PooledValuesHead = { kind: 'pooled', outputs: 2 }

function codeOf(run: () => unknown): string | undefined {
  try {
    run()
  } catch (error) {
    return error instanceof GpuEngineError ? error.diagnostic.code : 'not a GpuEngineError'
  }
  return undefined
}

describe('pooled decode', () => {
  it('returns the label with the largest logit, the first on a tie', () => {
    expect(pooled.decode(classHead, Float32Array.of(0, 3, 1), 4)).toBe('request')
    expect(pooled.decode(classHead, Float32Array.of(2, 1, 2), 1)).toBe('question')
  })

  it('returns the logits as numbers for a values head', () => {
    expect(pooled.decode(valuesHead, Float32Array.of(0.5, -2), 3)).toEqual([0.5, -2])
  })
})

describe('pooled gold encoding', () => {
  it('maps a class label to its index and values to floats', () => {
    expect([...pooledTrain.encodeGold(classHead, 'statement', { count: 3, tokens: 3 })]).toEqual([2])
    expect([...pooledTrain.encodeGold(valuesHead, [0.5, -2], { count: 3, tokens: 3 })]).toEqual([0.5, -2])
  })

  it('reports DATA_LABEL_UNKNOWN for a label outside the head', () => {
    expect(codeOf(() => pooledTrain.encodeGold(classHead, 'command', { count: 1, tokens: 1 }))).toBe(
      'DATA_LABEL_UNKNOWN',
    )
  })

  it('reports DATA_ROW_INVALID for gold in the wrong shape', () => {
    expect(codeOf(() => pooledTrain.encodeGold(classHead, ['question'], { count: 1, tokens: 1 }))).toBe(
      'DATA_ROW_INVALID',
    )
    expect(codeOf(() => pooledTrain.encodeGold(valuesHead, 'question', { count: 1, tokens: 1 }))).toBe(
      'DATA_ROW_INVALID',
    )
    expect(codeOf(() => pooledTrain.encodeGold(valuesHead, [1], { count: 1, tokens: 1 }))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => pooledTrain.encodeGold(valuesHead, [1, Number.NaN], { count: 1, tokens: 1 }))).toBe(
      'DATA_ROW_INVALID',
    )
    expect(codeOf(() => pooledTrain.encodeGold(valuesHead, ['a', 'b'], { count: 1, tokens: 1 }))).toBe(
      'DATA_ROW_INVALID',
    )
  })
})

describe('pooled init', () => {
  it('draws Glorot uniform weights over [out, 2 * in] and zero biases, the same for the same seed', () => {
    const { op, size } = planOp(classHead, 5)
    const a = new Float32Array(size)
    const b = new Float32Array(size)
    pooledTrain.init(op, a, testRandom(3))
    pooledTrain.init(op, b, testRandom(3))
    expect(a).toEqual(b)
    const limit = Math.sqrt(6 / 13)
    const weights = [...a.subarray(0, 30)].map(Math.abs)
    expect(Math.max(...weights)).toBeLessThanOrEqual(limit)
    expect(Math.max(...weights)).toBeGreaterThan(limit / 2)
    expect([...a.subarray(30)]).toEqual([0, 0, 0])
  })
})

// Synthetic tasks. Filler words carry nothing; the answer sits in one or a few marker words anywhere in the input,
// so only pooling over every token finds it.
const filler = ['the', 'a', 'red', 'blue', 'old', 'new', 'big', 'small', 'box', 'car', 'tree', 'road', 'lamp', 'cup']
const markers: Readonly<Record<string, readonly string[]>> = {
  question: ['why', 'how', 'when', 'where'],
  request: ['please', 'kindly', 'pls'],
  statement: ['indeed', 'today', 'yesterday', 'often'],
}
const hot = ['fire', 'sun', 'oven']
const cold = ['ice', 'snow', 'frost']

function pick<T>(random: () => number, list: readonly T[]): T {
  const value = list[Math.floor(random() * list.length)]
  if (value === undefined) throw new Error('pick from an empty list')
  return value
}

function words(random: () => number, length: number): string[] {
  return Array.from({ length }, () => pick(random, filler))
}

/** The label is the class of the one marker word, placed anywhere among 3 to 9 filler words. */
function classTask(seed: number, count: number): Example[] {
  const random = testRandom(seed)
  return Array.from({ length: count }, () => {
    const label = pick(random, classHead.labels)
    const tokens = words(random, 3 + Math.floor(random() * 7))
    tokens.splice(Math.floor(random() * (tokens.length + 1)), 0, pick(random, markers[label] ?? []))
    return { input: tokens.join(' '), gold: label }
  })
}

/** values[0] = the share of tokens that are hot words (a mean); values[1] = 1 when any cold word appears (a max). */
function valuesTask(seed: number, count: number): Example[] {
  const random = testRandom(seed)
  return Array.from({ length: count }, () => {
    const tokens = words(random, 4 + Math.floor(random() * 6)).map((word) =>
      random() < 0.3 ? pick(random, hot) : word,
    )
    const anyCold = random() < 0.5
    if (anyCold) tokens[Math.floor(random() * tokens.length)] = pick(random, cold)
    const hotShare = tokens.filter((word) => hot.includes(word)).length / tokens.length
    return { input: tokens.join(' '), gold: [hotShare, anyCold ? 1 : 0] }
  })
}

const options: TrainOptions = {
  seeds: [1],
  epochs: 30,
  batch: 16,
  learningRate: 0.02,
  warmup: 0.1,
  budgetSeconds: 60,
}

const netOf = { input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 64, k: 2 })] }) } as const

const classModel = defineModel({
  name: 'pooled-class',
  ...netOf,
  net: [l.embed({ size: 12 }), l.dense({ size: 12, activation: 'relu' })],
  head: { kind: 'pooled', labels: ['question', 'request', 'statement'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 20000, macsPerToken: 5000 },
})

const valuesModel = defineModel({
  name: 'pooled-values',
  ...netOf,
  net: [l.embed({ size: 12 }), l.dense({ size: 12, activation: 'relu' })],
  head: { kind: 'pooled', outputs: 2 },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 20000, macsPerToken: 5000 },
})

function isQuantized(modelPlan: ModelPlan, weights: Float32Array): boolean {
  const again = new Float32Array(weights.length)
  quantizeInto(modelPlan, weights, again)
  return again.every((value, index) => Object.is(value, weights[index]))
}

function logitsOf(modelPlan: ModelPlan, weights: Float32Array, example: Example): Float32Array {
  const { rows, count } = featurize(modelPlan.definition.input, example.input)
  return forward(modelPlan, weights, rows, count)
}

describe('training a pooled head through train()', () => {
  it('class: reaches >= 0.98 quantized held-out accuracy (measured 1.00), and loadModel on the CPU decodes the same labels', async () => {
    const result = await train(classModel, { train: classTask(1, 400), dev: classTask(2, 100) }, options)
    expect(isQuantized(result.plan, result.weights)).toBe(true)
    const heldOut = classTask(3, 200)
    let right = 0
    for (const example of heldOut) {
      if (pooled.decode(classHead, logitsOf(result.plan, result.weights, example), 0) === example.gold) right++
    }
    expect(right / heldOut.length).toBeGreaterThanOrEqual(0.98)

    const model = await loadModel(encode(toWeightsFile(result.plan, result.weights)), {
      backend: 'cpu',
      definition: classModel,
    })
    for (const example of heldOut) {
      const input = typeof example.input === 'string' ? example.input : example.input.text
      const output = await model.run(input)
      expectTypeOf(output).toEqualTypeOf<RunResult<'question' | 'request' | 'statement'>>()
      expect(output).toEqual([undefined, pooled.decode(classHead, logitsOf(result.plan, result.weights, example), 0)])
    }
    expect(await model.run('')).toEqual([undefined, expect.any(String)])
  })

  it('values: reaches a quantized held-out mean absolute error <= 0.02 (measured 0.0047), and loadModel on the CPU returns the same numbers', async () => {
    const result = await train(valuesModel, { train: valuesTask(1, 400), dev: valuesTask(2, 100) }, options)
    expect(isQuantized(result.plan, result.weights)).toBe(true)
    const heldOut = valuesTask(3, 200)
    let error = 0
    for (const example of heldOut) {
      const values = pooled.decode(valuesHead, logitsOf(result.plan, result.weights, example), 0)
      const gold = example.gold
      if (typeof values === 'string' || typeof gold === 'string') throw new Error('a values head gives numbers')
      error += (Math.abs((values[0] ?? 0) - Number(gold[0])) + Math.abs((values[1] ?? 0) - Number(gold[1]))) / 2
    }
    expect(error / heldOut.length).toBeLessThanOrEqual(0.02)

    const model = await loadModel(encode(toWeightsFile(result.plan, result.weights)), {
      backend: 'cpu',
      definition: valuesModel,
    })
    for (const example of heldOut) {
      const input = typeof example.input === 'string' ? example.input : example.input.text
      const output = await model.run(input)
      expectTypeOf(output).toEqualTypeOf<RunResult<number[]>>()
      expect(output).toEqual([undefined, pooled.decode(valuesHead, logitsOf(result.plan, result.weights, example), 0)])
    }
  })
})
