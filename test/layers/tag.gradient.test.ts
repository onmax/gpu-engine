import { describe, expect, it } from 'vite-plus/test'
import { tag } from '../../src/heads/tag.ts'
import { tagTrain } from '../../src/heads/tag.train.ts'
import type { OpCache } from '../../src/kit/ops.ts'
import type { TagHead } from '../../src/types.ts'
import { gradcheck, planOp, testRandom } from '../helpers/gradcheck.ts'

const head: TagHead = { kind: 'tag', labels: ['amount', 'from', 'to', 'none'] }

describe('tag backward pass', () => {
  it.each([
    [5, 3],
    [1, 1],
    [6, 4],
  ])('matches central differences for every weight and input with in %i, n %i', (inWidth, n) => {
    expect(gradcheck({ forward: tag, train: tagTrain }, head, { inWidth, n })).toEqual({
      weights: 4 * inWidth + 4,
      inputs: n * inWidth,
    })
  })
})

describe('tag loss', () => {
  it('is log(labels) per token for zero logits, with gradient (1 / labels - onehot) / n', () => {
    const { loss, dLogits } = tagTrain.loss(head, new Float32Array(8), Int32Array.from([0, 3]), 2)
    expect(loss).toBeCloseTo(Math.log(4), 12)
    expect([...dLogits]).toEqual([-0.375, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, -0.375])
  })

  it('stays finite for large logits', () => {
    const logits = Float32Array.from([1000, -1000, 0, 500])
    const { loss, dLogits } = tagTrain.loss(head, logits, Int32Array.from([1]), 1)
    expect(loss).toBeCloseTo(2000, 6)
    expect([...dLogits].every(Number.isFinite)).toBe(true)
  })

  it.each([1e20, -1e20, 3.4028234663852886e38, -3.4028234663852886e38])(
    'is log(labels) with gradient (1 / labels - onehot) / n for equal logits at %d',
    (value) => {
      const logits = new Float32Array(8).fill(value)
      const { loss, dLogits } = tagTrain.loss(head, logits, Int32Array.from([0, 3]), 2)
      expect(loss).toBeCloseTo(Math.log(4), 12)
      expect([...dLogits]).toEqual([-0.375, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, -0.375])
    },
  )

  it('is zero with no gradient for zero tokens', () => {
    expect(tagTrain.loss(head, new Float32Array(0), new Int32Array(0), 0)).toEqual({
      loss: 0,
      dLogits: new Float32Array(0),
    })
  })

  it('matches central differences of the loss for every logit', () => {
    const random = testRandom(11)
    const n = 5
    const logits = Float64Array.from({ length: n * 4 }, () => random() * 6 - 3)
    const gold = Int32Array.from({ length: n }, () => Math.floor(random() * 4))
    const { dLogits } = tagTrain.loss(head, Float32Array.from(logits), gold, n)
    const epsilon = 1e-3
    for (let k = 0; k < logits.length; k++) {
      const up = Float32Array.from(logits)
      up[k] = (logits[k] ?? 0) + epsilon
      const down = Float32Array.from(logits)
      down[k] = (logits[k] ?? 0) - epsilon
      const numeric =
        (tagTrain.loss(head, up, gold, n).loss - tagTrain.loss(head, down, gold, n).loss) /
        ((up[k] ?? 0) - (down[k] ?? 0))
      expect(Math.abs((dLogits[k] ?? 0) - numeric)).toBeLessThanOrEqual(1e-4)
    }
  })

  it('matches central differences of the loss for every weight and input, through the linear step', () => {
    const random = testRandom(13)
    const inWidth = 3
    const n = 4
    const { op, size } = planOp(head, inWidth, { offset: 2 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const x = Float32Array.from({ length: n * inWidth }, () => random() * 2 - 1)
    const gold = Int32Array.from([2, 0, 3, 1])
    const lossOf = (weights: Float32Array, input: Float32Array) =>
      tagTrain.loss(head, tag.forward(op, weights, input, n), gold, n).loss

    const cache: OpCache = new Map()
    const { dLogits } = tagTrain.loss(head, tag.forward(op, w, x, n, cache), gold, n)
    const grads = new Float32Array(size)
    const dx = tagTrain.backward(op, w, grads, cache, dLogits, n)
    const epsilon = 1e-3
    const numeric = (values: Float32Array, k: number, evaluate: (shifted: Float32Array) => number) => {
      const up = values.slice()
      up[k] = (values[k] ?? 0) + epsilon
      const down = values.slice()
      down[k] = (values[k] ?? 0) - epsilon
      return (evaluate(up) - evaluate(down)) / ((up[k] ?? 0) - (down[k] ?? 0))
    }
    for (let k = 2; k < size; k++) {
      expect(Math.abs((grads[k] ?? 0) - numeric(w, k, (shifted) => lossOf(shifted, x)))).toBeLessThanOrEqual(1e-4)
    }
    for (let k = 0; k < x.length; k++) {
      expect(Math.abs((dx?.[k] ?? 0) - numeric(x, k, (shifted) => lossOf(w, shifted)))).toBeLessThanOrEqual(1e-4)
    }
  })
})

describe('tag forward pass', () => {
  it('plans [labels, in] weights and a bias, with in * labels multiply-adds per token', () => {
    const { op, size } = planOp(head, 3)
    expect(op.outWidth).toBe(4)
    expect(op.macs).toBe(12)
    expect(op.tensors.map(({ name, shape }) => [name, shape])).toEqual([
      ['0.tag.weight', [4, 3]],
      ['0.tag.bias', [4]],
    ])
    expect(size).toBe(16)
  })

  it('computes W x + b per token with no activation', () => {
    const two: TagHead = { kind: 'tag', labels: ['yes', 'no'] }
    const { op } = planOp(two, 2)
    const w = Float32Array.from([1, 2, -3, 1, 0.5, 0])
    expect([...tag.forward(op, w, Float32Array.from([1, 1, 0.5, -1]), 2)]).toEqual([3.5, -2, -1, -2.5])
  })
})

describe('tag init', () => {
  it('draws Glorot uniform weights and zero biases, the same for the same seed', () => {
    const { op, size } = planOp(head, 10)
    const a = new Float32Array(size)
    const b = new Float32Array(size)
    tagTrain.init(op, a, testRandom(3))
    tagTrain.init(op, b, testRandom(3))
    expect(a).toEqual(b)
    const limit = Math.sqrt(6 / 14)
    const weights = [...a.subarray(0, 40)].map(Math.abs)
    expect(Math.max(...weights)).toBeLessThanOrEqual(limit)
    expect(Math.max(...weights)).toBeGreaterThan(limit / 2)
    expect([...a.subarray(40)]).toEqual([0, 0, 0, 0])
  })
})
