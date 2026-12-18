import { describe, expect, it } from 'vite-plus/test'
import type { OpCache, TrainOp } from '../../src/kit/ops.ts'
import { planOp as planModelOp } from '../../src/kit/plan.ts'
import { biScan } from '../../src/layers/biscan.ts'
import { biScanTrain } from '../../src/layers/biscan.train.ts'
import type { BiScanLayer } from '../../src/types.ts'
import { emptyLayout, gradcheck, planOp, testRandom } from '../helpers/gradcheck.ts'

const layer = (size: number): BiScanLayer => ({ kind: 'biScan', size })
const ops = { forward: biScan, train: biScanTrain }
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

describe('biScan backward pass', () => {
  it.each([
    [3, 4, 5],
    [1, 2, 4],
    [2, 3, 1],
    [4, 3, 2],
  ])('matches central differences with size %i, in %i, n %i', (size, inWidth, n) => {
    const result = gradcheck(ops, layer(size), { inWidth, n })
    expect(result).toEqual({ weights: 2 * (2 * size * inWidth + 2 * size), inputs: n * inWidth })
  })

  it('matches with large weights, where gates sit near 0 and 1', () => {
    expect(gradcheck(ops, layer(2), { inWidth: 3, n: 6, weightScale: 2, seed: 9 }).weights).toBe(32)
  })

  it('is caught by the checker when the gradient stops flowing back through time', () => {
    const broken: TrainOp<BiScanLayer> = {
      init: (op, w, random) => biScanTrain.init(op, w, random),
      backward(op, w, grads, cache, dy, n) {
        // Run each token on its own, so no gradient reaches earlier states.
        const dx = new Float32Array(n * op.inWidth)
        for (let t = 0; t < n; t++) {
          const single: OpCache = new Map()
          biScan.forward(
            op,
            w,
            (cache.get('x') ?? new Float32Array(0)).slice(t * op.inWidth, (t + 1) * op.inWidth),
            1,
            single,
          )
          const part = biScanTrain.backward(op, w, grads, single, dy.slice(t * op.outWidth, (t + 1) * op.outWidth), 1)
          dx.set(part ?? [], t * op.inWidth)
        }
        return dx
      },
    }
    expect(() => gradcheck({ forward: biScan, train: broken }, layer(2), { inWidth: 2, n: 3 })).toThrow(/analytic/)
  })

  it('matches central differences through two stacked scans', () => {
    const random = testRandom(5)
    const first = planModelOp(layer(3), 4, emptyLayout, 0, 0)
    const second = planModelOp(layer(2), first.op.outWidth, emptyLayout, 1, first.end)
    const n = 4
    const w = Float32Array.from({ length: second.end }, () => (random() * 2 - 1) * 0.8)
    const x = Float32Array.from({ length: n * 4 }, () => random() * 2 - 1)
    const r = Float32Array.from({ length: n * second.op.outWidth }, () => random() * 2 - 1)
    const run = (weights: Float32Array, input: Float32Array) =>
      biScan.forward(second.op, weights, biScan.forward(first.op, weights, input, n), n)
    const loss = (weights: Float32Array, input: Float32Array) =>
      run(weights, input).reduce((sum, value, k) => sum + value * (r[k] ?? 0), 0)

    const firstCache: OpCache = new Map()
    const secondCache: OpCache = new Map()
    biScan.forward(second.op, w, biScan.forward(first.op, w, x, n, firstCache), n, secondCache)
    const grads = new Float32Array(w.length)
    const dMiddle = biScanTrain.backward(second.op, w, grads, secondCache, r, n)
    const dx = biScanTrain.backward(first.op, w, grads, firstCache, dMiddle ?? new Float32Array(0), n)

    const epsilon = 1e-3
    const failures: string[] = []
    const compare = (what: string, analytic: number, numeric: number) => {
      if (!(Math.abs(analytic - numeric) <= 1e-3 + 1e-2 * Math.abs(numeric))) {
        failures.push(`${what}: analytic ${analytic}, numeric ${numeric}`)
      }
    }
    for (let k = 0; k < w.length; k++) {
      const shifted = w.slice()
      shifted[k] = (w[k] ?? 0) + epsilon
      const up = shifted[k] ?? 0
      const lossUp = loss(shifted, x)
      shifted[k] = (w[k] ?? 0) - epsilon
      const down = shifted[k] ?? 0
      compare(`weight ${k}`, grads[k] ?? 0, (lossUp - loss(shifted, x)) / (up - down))
    }
    for (let k = 0; k < x.length; k++) {
      const shifted = x.slice()
      shifted[k] = (x[k] ?? 0) + epsilon
      const up = shifted[k] ?? 0
      const lossUp = loss(w, shifted)
      shifted[k] = (x[k] ?? 0) - epsilon
      const down = shifted[k] ?? 0
      compare(`input ${k}`, dx?.[k] ?? 0, (lossUp - loss(w, shifted)) / (up - down))
    }
    expect(failures).toEqual([])
    expect(w.length).toBe(2 * (2 * 3 * 4 + 6) + 2 * (2 * 2 * 6 + 4))
  })
})

describe('biScan forward pass', () => {
  it('plans eight tensors, forward direction first, with 4 * size * in + 2 * size multiply-adds', () => {
    const { op, size } = planOp(layer(2), 3)
    expect(op.outWidth).toBe(4)
    expect(op.macs).toBe(4 * 2 * 3 + 2 * 2)
    expect(op.tensors.map(({ name, offset, length }) => [name, offset, length])).toEqual([
      ['0.biScan.forward.gateWeight', 0, 6],
      ['0.biScan.forward.gateBias', 6, 2],
      ['0.biScan.forward.candidateWeight', 8, 6],
      ['0.biScan.forward.candidateBias', 14, 2],
      ['0.biScan.backward.gateWeight', 16, 6],
      ['0.biScan.backward.gateBias', 22, 2],
      ['0.biScan.backward.candidateWeight', 24, 6],
      ['0.biScan.backward.candidateBias', 30, 2],
    ])
    expect(size).toBe(32)
  })

  it('computes state = gate * previous + (1 - gate) * tanh, forward channels then backward channels', () => {
    const { op } = planOp(layer(1), 1)
    // Forward: gate weight 0, gate bias 0 (gate 0.5), candidate weight 1. Backward: gate bias ln 3 (gate 0.75),
    // candidate weight -1, candidate bias 0.5.
    const w = Float32Array.from([0, 0, 1, 0, 0, Math.log(3), -1, 0.5])
    const x = Float32Array.from([1, -2, 0.5])
    const y = biScan.forward(op, w, x, 3)
    const forwardStates: number[] = []
    let state = 0
    for (const value of x) {
      state = Math.fround(0.5 * state + 0.5 * Math.fround(Math.tanh(value)))
      forwardStates.push(state)
    }
    const g = Math.fround(sigmoid(Math.log(3)))
    const backwardStates: number[] = []
    state = 0
    for (const value of [...x].toReversed()) {
      state = Math.fround(g * state + (1 - g) * Math.fround(Math.tanh(-value + 0.5)))
      backwardStates.unshift(state)
    }
    expect([...y]).toEqual(forwardStates.flatMap((forwardState, t) => [forwardState, backwardStates[t]]))
  })

  it('keeps every state inside (-1, 1) over a long input with saturated candidates', () => {
    const { op, size } = planOp(layer(2), 2)
    const w = new Float32Array(size).fill(20)
    const x = new Float32Array(2 * 200).fill(1)
    for (const value of biScan.forward(op, w, x, 200)) expect(Math.abs(value)).toBeLessThanOrEqual(1)
  })

  it('returns an empty output for zero tokens', () => {
    const { op, size } = planOp(layer(2), 3)
    expect(biScan.forward(op, new Float32Array(size), new Float32Array(0), 0)).toEqual(new Float32Array(0))
  })
})

describe('biScan init', () => {
  it('draws Glorot uniform weights, gate biases from 0 to 3, zero candidate biases, the same for the same seed', () => {
    const { op, size } = planOp(layer(4), 6)
    const a = new Float32Array(size)
    const b = new Float32Array(size)
    biScanTrain.init(op, a, testRandom(3))
    biScanTrain.init(op, b, testRandom(3))
    expect(a).toEqual(b)
    const limit = Math.sqrt(6 / 10)
    for (const direction of [0, 4]) {
      const [gateWeight, gateBias, candidateWeight, candidateBias] = op.tensors.slice(direction, direction + 4)
      for (const tensor of [gateWeight, candidateWeight]) {
        const values = [...a.subarray(tensor?.offset, (tensor?.offset ?? 0) + (tensor?.length ?? 0))]
        expect(Math.max(...values.map(Math.abs))).toBeLessThanOrEqual(limit)
        expect(Math.max(...values.map(Math.abs))).toBeGreaterThan(limit / 2)
      }
      expect([...a.subarray(gateBias?.offset, (gateBias?.offset ?? 0) + 4)]).toEqual([0, 1, 2, 3])
      expect([...a.subarray(candidateBias?.offset, (candidateBias?.offset ?? 0) + 4)]).toEqual([0, 0, 0, 0])
    }
  })

  it('starts the one gate bias of a size 1 scan at 0', () => {
    const { op, size } = planOp(layer(1), 2)
    const w = new Float32Array(size)
    biScanTrain.init(op, w, testRandom(1))
    expect([w[2], w[8]]).toEqual([0, 0])
  })
})
