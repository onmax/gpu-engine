import { describe, expect, it } from 'vite-plus/test'
import type { TrainOp } from '../../src/kit/ops.ts'
import { dense } from '../../src/layers/dense.ts'
import { denseTrain } from '../../src/layers/dense.train.ts'
import type { Activation, DenseLayer } from '../../src/types.ts'
import { gradcheck, planOp, testRandom } from '../helpers/gradcheck.ts'

const activations: readonly Activation[] = ['relu', 'tanh', 'none']
const layer = (activation: Activation, size = 4): DenseLayer => ({ kind: 'dense', size, activation })

describe('dense backward pass', () => {
  it.each(activations)('matches central differences for every weight and input with %s', (activation) => {
    const result = gradcheck({ forward: dense, train: denseTrain }, layer(activation), { inWidth: 5, n: 3 })
    expect(result).toEqual({ weights: 4 * 5 + 4, inputs: 3 * 5 })
  })

  it('matches for one token and for a single output', () => {
    expect(gradcheck({ forward: dense, train: denseTrain }, layer('tanh', 1), { inWidth: 3, n: 1 })).toEqual({
      weights: 4,
      inputs: 3,
    })
  })

  it('is caught by the checker when the bias gradient is dropped', () => {
    const broken: TrainOp<DenseLayer> = {
      init: (op, w, random) => denseTrain.init(op, w, random),
      backward(op, w, grads, cache, dy, n) {
        const [, bias] = op.tensors
        const saved = grads.slice(bias?.offset, (bias?.offset ?? 0) + (bias?.length ?? 0))
        const dx = denseTrain.backward(op, w, grads, cache, dy, n)
        grads.set(saved, bias?.offset)
        return dx
      },
    }
    expect(() => gradcheck({ forward: dense, train: broken }, layer('none'), { inWidth: 3, n: 2 })).toThrow(
      /weight 12: analytic/,
    )
  })
})

describe('dense forward pass', () => {
  it('plans a [size, inWidth] weight and a bias, with size * inWidth multiply-adds per token', () => {
    const { op, size } = planOp(dense, layer('relu', 3), 2)
    expect(op.outWidth).toBe(3)
    expect(op.macs).toBe(6)
    expect(op.tensors.map(({ name, shape, offset, length }) => ({ name, shape, offset, length }))).toEqual([
      { name: 'weight', shape: [3, 2], offset: 0, length: 6 },
      { name: 'bias', shape: [3], offset: 6, length: 3 },
    ])
    expect(size).toBe(9)
  })

  it('computes act(W x + b) per token, row-major', () => {
    const { op } = planOp(dense, layer('relu', 2), 2)
    // W = [[1, 2], [-3, 1]], b = [0.5, 0]
    const w = Float32Array.from([1, 2, -3, 1, 0.5, 0])
    const x = Float32Array.from([1, 1, 0.5, -1])
    expect([...dense.forward(op, w, x, 2)]).toEqual([3.5, 0, 0, 0])
    const linear = planOp(dense, layer('none', 2), 2).op
    expect([...dense.forward(linear, w, x, 2)]).toEqual([3.5, -2, -1, -2.5])
    const tanh = planOp(dense, layer('tanh', 2), 2).op
    expect([...dense.forward(tanh, w, x, 2)]).toEqual([3.5, -2, -1, -2.5].map((z) => Math.fround(Math.tanh(z))))
  })
})

describe('dense init', () => {
  it('draws He (relu) or Glorot (tanh, none) uniform weights, zero biases, the same for the same seed', () => {
    for (const activation of activations) {
      const { op, size } = planOp(dense, layer(activation, 6), 10)
      const a = new Float32Array(size)
      const b = new Float32Array(size)
      denseTrain.init(op, a, testRandom(3))
      denseTrain.init(op, b, testRandom(3))
      expect(a).toEqual(b)
      const limit = Math.sqrt(activation === 'relu' ? 6 / 10 : 6 / 16)
      const weights = [...a.subarray(0, 60)]
      expect(Math.max(...weights.map(Math.abs))).toBeLessThanOrEqual(limit)
      expect(Math.max(...weights.map(Math.abs))).toBeGreaterThan(limit / 2)
      expect([...a.subarray(60)]).toEqual([0, 0, 0, 0, 0, 0])
    }
  })
})
