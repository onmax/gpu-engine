// `biScan` layer: initialisation and hand-written backward pass through time.

import type { OpCache, TrainOp } from '../kit/ops.ts'
import type { BiScanLayer } from '../types.ts'
import { biScanTensors, scanToken } from './biscan.ts'

function cached(cache: OpCache, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`biScan backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

export const biScanTrain: TrainOp<BiScanLayer> = {
  // Glorot uniform weights. Gate biases spread evenly from 0 to 3 across the channels, so some channels forget
  // within a step and others hold a token for about twenty; candidate biases start at zero.
  init(op, w, random) {
    const { inWidth } = op
    const size = op.spec.size
    const limit = Math.sqrt(6 / (inWidth + size))
    for (const tensors of biScanTensors(op)) {
      for (let k = 0; k < size * inWidth; k++) w[tensors.gateWeight + k] = (random() * 2 - 1) * limit
      for (let k = 0; k < size * inWidth; k++) w[tensors.candidateWeight + k] = (random() * 2 - 1) * limit
      for (let d = 0; d < size; d++) w[tensors.gateBias + d] = (3 * d) / Math.max(1, size - 1)
      w.fill(0, tensors.candidateBias, tensors.candidateBias + size)
    }
  },

  backward(op, w, grads, cache, dy, n) {
    const { inWidth, outWidth } = op
    const size = op.spec.size
    const x = cached(cache, 'x')
    const gate = cached(cache, 'gate')
    const squashed = cached(cache, 'tanh')
    const y = cached(cache, 'y')
    const dx = new Float64Array(n * inWidth)

    for (const [direction, tensors] of biScanTensors(op).entries()) {
      const column = direction * size
      // Gradients before the sigmoid and the tanh, per token and channel of this direction.
      const dzGate = new Float64Array(n * size)
      const dzCandidate = new Float64Array(n * size)
      for (let d = 0; d < size; d++) {
        // The direction is undone in reverse: the forward one right to left, the backward one left to right.
        let carry = 0
        for (let step = n - 1; step >= 0; step--) {
          const t = scanToken(direction, step, n)
          const k = t * outWidth + column + d
          const previous = step === 0 ? 0 : (y[scanToken(direction, step - 1, n) * outWidth + column + d] ?? 0)
          const g = gate[k] ?? 0
          const u = squashed[k] ?? 0
          const dState = (dy[k] ?? 0) + carry
          dzGate[t * size + d] = dState * (previous - u) * g * (1 - g)
          dzCandidate[t * size + d] = dState * (1 - g) * (1 - u * u)
          carry = dState * g
        }
      }

      const linear = [
        [tensors.gateWeight, tensors.gateBias, dzGate],
        [tensors.candidateWeight, tensors.candidateBias, dzCandidate],
      ] as const
      for (const [weight, bias, dz] of linear) {
        for (let d = 0; d < size; d++) {
          let biasSum = 0
          for (let t = 0; t < n; t++) biasSum += dz[t * size + d] ?? 0
          grads[bias + d] = (grads[bias + d] ?? 0) + biasSum
          const row = weight + d * inWidth
          for (let i = 0; i < inWidth; i++) {
            let sum = 0
            for (let t = 0; t < n; t++) sum += (dz[t * size + d] ?? 0) * (x[t * inWidth + i] ?? 0)
            grads[row + i] = (grads[row + i] ?? 0) + sum
          }
        }
        for (let t = 0; t < n; t++) {
          for (let i = 0; i < inWidth; i++) {
            let sum = dx[t * inWidth + i] ?? 0
            for (let d = 0; d < size; d++) sum += (w[weight + d * inWidth + i] ?? 0) * (dz[t * size + d] ?? 0)
            dx[t * inWidth + i] = sum
          }
        }
      }
    }
    return Float32Array.from(dx)
  },
}
