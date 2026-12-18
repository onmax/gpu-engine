import { describe, expect, it } from 'vite-plus/test'
import { conv } from '../../src/layers/conv.ts'
import { convTrain } from '../../src/layers/conv.train.ts'
import type { ConvLayer } from '../../src/types.ts'
import { gradcheck, planOp, testRandom } from '../helpers/gradcheck.ts'

const layer = (taps: number): ConvLayer => ({ kind: 'conv', taps })

describe('conv backward pass', () => {
  it.each([1, 3, 5, 7])('matches central differences for every weight and input with %i taps', (taps) => {
    const result = gradcheck({ forward: conv, train: convTrain }, layer(taps), { inWidth: 3, n: 6 })
    expect(result).toEqual({ weights: taps * 3 + 3, inputs: 6 * 3 })
  })

  it.each([
    [3, 1],
    [3, 2],
    [5, 1],
    [5, 3],
    [7, 2],
    [9, 4],
  ])('matches with %i taps on n = %i tokens, fewer tokens than taps reach', (taps, n) => {
    const result = gradcheck({ forward: conv, train: convTrain }, layer(taps), { inWidth: 2, n })
    expect(result).toEqual({ weights: taps * 2 + 2, inputs: n * 2 })
  })
})

describe('conv forward pass', () => {
  it('plans a [taps, in] kernel and a bias, keeps the width, with taps * in multiply-adds per token', () => {
    const { op, size } = planOp(layer(3), 4)
    expect(op.outWidth).toBe(4)
    expect(op.macs).toBe(12)
    expect(op.tensors.map(({ name, shape, offset, length }) => ({ name, shape, offset, length }))).toEqual([
      { name: '0.conv.kernel', shape: [3, 4], offset: 0, length: 12 },
      { name: '0.conv.bias', shape: [4], offset: 12, length: 4 },
    ])
    expect(size).toBe(16)
  })

  it('mixes each channel with the same channel of its neighbours, zero past the ends, then tanh', () => {
    const { op } = planOp(layer(3), 2)
    // kernel rows: tap 0 (previous token) [1, 0], tap 1 (same token) [2, 1], tap 2 (next token) [3, -1]; bias [0, 0.5]
    const w = Float32Array.from([1, 0, 2, 1, 3, -1, 0, 0.5])
    const x = Float32Array.from([0.25, 1, 0.5, 2, 0.75, 3])
    const z = [2 * 0.25 + 3 * 0.5, 0.5 + 1 - 2, 0.25 + 2 * 0.5 + 3 * 0.75, 0.5 + 2 - 3, 0.5 + 2 * 0.75, 0.5 + 3]
    expect([...conv.forward(op, w, x, 3)]).toEqual(z.map((value) => Math.fround(Math.tanh(value))))
  })

  it('sees only the token itself when n = 1, whatever the taps', () => {
    const { op } = planOp(layer(5), 1)
    const w = Float32Array.from([9, 9, 0.5, 9, 9, 0.1])
    expect([...conv.forward(op, w, Float32Array.from([0.4]), 1)]).toEqual([Math.fround(Math.tanh(0.3))])
  })
})

describe('conv init', () => {
  it('starts the centre tap at 1, the other taps within 0.1, the bias at zero, the same for the same seed', () => {
    const { op, size } = planOp(layer(5), 6)
    const a = new Float32Array(size)
    const b = new Float32Array(size)
    convTrain.init(op, a, testRandom(3))
    convTrain.init(op, b, testRandom(3))
    expect(a).toEqual(b)
    expect([...a.subarray(12, 18)]).toEqual([1, 1, 1, 1, 1, 1])
    const others = [...a.subarray(0, 12), ...a.subarray(18, 30)]
    expect(Math.max(...others.map(Math.abs))).toBeLessThanOrEqual(0.1)
    expect(Math.max(...others.map(Math.abs))).toBeGreaterThan(0.05)
    expect([...a.subarray(30)]).toEqual([0, 0, 0, 0, 0, 0])
  })
})
