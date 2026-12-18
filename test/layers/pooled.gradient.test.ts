import { describe, expect, it } from 'vite-plus/test'
import { features as f, layers as l } from '../../src/define.ts'
import { pool, pooled } from '../../src/heads/pooled.ts'
import { poolBackward, pooledTrain } from '../../src/heads/pooled.train.ts'
import type { EncodedGold, OpCache } from '../../src/kit/ops.ts'
import { plan } from '../../src/kit/plan.ts'
import { lossAndGradients, meanLoss, prepareExamples } from '../../src/train/trainer.ts'
import type { Example, ModelDefinition, PooledClassHead, PooledValuesHead } from '../../src/types.ts'
import { gradcheck, planOp, testRandom } from '../helpers/gradcheck.ts'

const classHead: PooledClassHead = { kind: 'pooled', labels: ['question', 'request', 'statement'] }
const valuesHead: PooledValuesHead = { kind: 'pooled', outputs: 2 }

/** Central difference of `evaluate` in `values[k]`, with the step measured in float32. */
function numeric(values: Float32Array, k: number, evaluate: (shifted: Float32Array) => number, epsilon = 1e-3) {
  const up = values.slice()
  up[k] = (values[k] ?? 0) + epsilon
  const down = values.slice()
  down[k] = (values[k] ?? 0) - epsilon
  return (evaluate(up) - evaluate(down)) / ((up[k] ?? 0) - (down[k] ?? 0))
}

describe('pool backward', () => {
  it.each([
    [4, 1],
    [3, 2],
    [5, 7],
  ])('matches central differences of mean then max for in %i, n %i', (inWidth, n) => {
    const random = testRandom(inWidth * 31 + n)
    const x = Float32Array.from({ length: n * inWidth }, () => random() * 2 - 1)
    const r = Float64Array.from({ length: 2 * inWidth }, () => random() * 2 - 1)
    const lossOf = (input: Float32Array) => {
      const { pooled: vector } = pool(input, n, inWidth)
      let sum = 0
      for (let j = 0; j < vector.length; j++) sum += (vector[j] ?? 0) * (r[j] ?? 0)
      return sum
    }
    const dx = poolBackward(r, pool(x, n, inWidth).argmax, n, inWidth)
    expect(dx).toHaveLength(n * inWidth)
    for (let k = 0; k < x.length; k++) {
      expect(Math.abs((dx[k] ?? 0) - numeric(x, k, lossOf))).toBeLessThanOrEqual(1e-4)
    }
  })

  it('routes the max gradient to the first token holding the max on a tie, and the mean evenly', () => {
    const x = Float32Array.from([2, 3, 5, 1, 5, 3])
    const { pooled: vector, argmax } = pool(x, 3, 2)
    expect([...vector]).toEqual([4, 7 / 3, 5, 3].map(Math.fround))
    expect([...argmax]).toEqual([1, 0])
    const dx = poolBackward([3, 6, 10, 20], argmax, 3, 2)
    expect([...dx]).toEqual([1, 2 + 20, 1 + 10, 2, 1, 2])
  })

  it('pools zero tokens to zeros with no input gradient', () => {
    const { pooled: vector, argmax } = pool(new Float32Array(0), 0, 3)
    expect([...vector]).toEqual([0, 0, 0, 0, 0, 0])
    expect([...argmax]).toEqual([-1, -1, -1])
    expect(poolBackward([1, 1, 1, 1, 1, 1], argmax, 0, 3)).toHaveLength(0)
  })
})

describe.each([
  ['class', classHead, 3],
  ['values', valuesHead, 2],
] as const)('pooled %s head backward pass', (_form, head, out) => {
  it.each([
    [5, 3],
    [1, 1],
    [4, 6],
    [3, 0],
  ])('matches central differences for every weight and input with in %i, n %i', (inWidth, n) => {
    expect(gradcheck({ forward: pooled, train: pooledTrain }, head, { inWidth, n })).toEqual({
      weights: out * 2 * inWidth + out,
      inputs: n * inWidth,
    })
  })
})

describe('pooled losses through the linear step', () => {
  it.each([
    ['class', classHead, Int32Array.of(2)],
    ['values', valuesHead, Float64Array.of(0.25, -1.5)],
  ] as const)('%s: matches central differences of the loss for every weight and input', (_form, head, gold) => {
    const random = testRandom(13)
    const inWidth = 3
    const n = 4
    const { op, size } = planOp(head, inWidth, { offset: 2 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const x = Float32Array.from({ length: n * inWidth }, () => random() * 2 - 1)
    const target: EncodedGold = gold
    const lossOf = (weights: Float32Array, input: Float32Array) =>
      pooledTrain.loss(head, pooled.forward(op, weights, input, n), target, n).loss

    const cache: OpCache = new Map()
    const { dLogits } = pooledTrain.loss(head, pooled.forward(op, w, x, n, cache), target, n)
    const grads = new Float32Array(size)
    const dx = pooledTrain.backward(op, w, grads, cache, dLogits, n)
    for (let k = 2; k < size; k++) {
      expect(Math.abs((grads[k] ?? 0) - numeric(w, k, (shifted) => lossOf(shifted, x)))).toBeLessThanOrEqual(1e-4)
    }
    for (let k = 0; k < x.length; k++) {
      expect(Math.abs((dx?.[k] ?? 0) - numeric(x, k, (shifted) => lossOf(w, shifted)))).toBeLessThanOrEqual(1e-4)
    }
  })

  it('class: is log(labels) for zero logits, with gradient 1 / labels - onehot', () => {
    const { loss, dLogits } = pooledTrain.loss(classHead, new Float32Array(3), Int32Array.of(1), 5)
    expect(loss).toBeCloseTo(Math.log(3), 12)
    expect([...dLogits]).toEqual([1 / 3, 1 / 3 - 1, 1 / 3].map(Math.fround))
  })

  it('class: stays finite for large logits', () => {
    const { loss, dLogits } = pooledTrain.loss(classHead, Float32Array.of(1000, -1000, 0), Int32Array.of(1), 1)
    expect(loss).toBeCloseTo(2000, 6)
    expect([...dLogits].every(Number.isFinite)).toBe(true)
  })

  it.each([1e20, -1e20, 3.4028234663852886e38, -3.4028234663852886e38])(
    'class: is log(labels) with gradient 1 / labels - onehot for equal logits at %d',
    (value) => {
      const { loss, dLogits } = pooledTrain.loss(classHead, new Float32Array(3).fill(value), Int32Array.of(1), 5)
      expect(loss).toBeCloseTo(Math.log(3), 12)
      expect([...dLogits]).toEqual([1 / 3, 1 / 3 - 1, 1 / 3].map(Math.fround))
    },
  )

  it('values: is the mean squared error, with gradient 2 * (logit - gold) / outputs', () => {
    const { loss, dLogits } = pooledTrain.loss(valuesHead, Float32Array.of(1, -2), Float64Array.of(0, 1), 3)
    expect(loss).toBe(5)
    expect([...dLogits]).toEqual([1, -3])
  })

  it.each([
    [16777217, 16777216, 1, -2],
    [1 + 2 ** -25, 1, 2 ** -50, -(2 ** -24)],
  ])('values: gold %d keeps its double value against logit %d', (gold, logit, loss, dLogit) => {
    const head: PooledValuesHead = { kind: 'pooled', outputs: 1 }
    const direct = pooledTrain.loss(head, Float32Array.of(logit), Float64Array.of(gold), 1)
    expect(direct.loss).toBe(loss)
    expect([...direct.dLogits]).toEqual([dLogit])
    const encoded = pooledTrain.encodeGold(head, [gold], { count: 1, tokens: 1 })
    expect([...encoded]).toEqual([gold])
    expect(pooledTrain.loss(head, Float32Array.of(logit), encoded, 1)).toEqual(direct)
  })

  it('values: a finite gold beyond float32 range stays finite and gives a finite loss', () => {
    const head: PooledValuesHead = { kind: 'pooled', outputs: 1 }
    const encoded = pooledTrain.encodeGold(head, [1e39], { count: 1, tokens: 1 })
    expect([...encoded]).toEqual([1e39])
    expect(pooledTrain.loss(head, new Float32Array(1), encoded, 1).loss).toBe(1e39 * 1e39)
  })

  it('values: the trainer prepares gold that keeps its double value through the loss', () => {
    const head: PooledValuesHead = { kind: 'pooled', outputs: 2 }
    const modelPlan = plan({
      name: 'precise-gold',
      input: f.tokens({ max: 4, rows: [f.shape()] }),
      net: [l.embed({ size: 2 })],
      head,
    })
    const [prepared] = prepareExamples(modelPlan, [{ input: 'a b', gold: [16777217, 1e39] }])
    if (!prepared) throw new Error('one example')
    expect([...prepared.gold]).toEqual([16777217, 1e39])
    const { loss, dLogits } = pooledTrain.loss(head, Float32Array.of(16777216, 0), prepared.gold, prepared.n)
    expect(loss).toBe((1 + 1e39 * 1e39) / 2)
    expect(dLogits[0]).toBe(-1)
    const weights = new Float32Array(modelPlan.size)
    expect(meanLoss(modelPlan, weights, [prepared])).toBe((16777217 * 16777217 + 1e39 * 1e39) / 2)
  })
})

describe('whole-model gradient with a pooled head', () => {
  const net: Omit<ModelDefinition, 'head'> = {
    name: 'tiny-pooled',
    input: f.tokens({ max: 6, rows: [f.shape(), f.hash({ buckets: 5, k: 2 })] }),
    net: [l.embed({ size: 3 }), l.conv({ taps: 3 }), l.biScan({ size: 2 }), l.dense({ size: 3, activation: 'tanh' })],
    budgets: { brotliBytes: 10000, macsPerToken: 10000 },
  }

  it.each([
    ['class', classHead, { input: 'can you shut the door', gold: 'request' }],
    ['values', valuesHead, { input: 'the Cat sat on 3 mats', gold: [0.5, -1] }],
  ] as const)(
    '%s: the trainer reaches every op and matches central differences for every weight',
    (_form, head, example: Example) => {
      const modelPlan = plan({ ...net, head })
      const random = testRandom(11)
      const weights = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.6)
      const [prepared] = prepareExamples(modelPlan, [example])
      if (!prepared) throw new Error('one example')
      const grads = new Float32Array(modelPlan.size)
      const loss = lossAndGradients(modelPlan, weights, prepared, grads)
      expect(loss).toBeCloseTo(meanLoss(modelPlan, weights, [prepared]), 6)
      const failures: string[] = []
      for (let k = 0; k < modelPlan.size; k++) {
        const value = numeric(weights, k, (shifted) => meanLoss(modelPlan, shifted, [prepared]))
        const analytic = grads[k] ?? 0
        if (!(Math.abs(analytic - value) <= 1e-3 + 1e-2 * Math.abs(value))) {
          failures.push(`weight ${k}: analytic ${analytic}, numeric ${value}`)
        }
      }
      expect(failures).toEqual([])
      for (const op of modelPlan.ops) {
        const reached = op.tensors.some((tensor) =>
          grads.subarray(tensor.offset, tensor.offset + tensor.length).some((value) => value !== 0),
        )
        expect(reached, `op ${op.index} (${op.spec.kind})`).toBe(true)
      }
    },
  )
})
