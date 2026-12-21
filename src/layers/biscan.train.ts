// `biScan` layer: initialisation and hand-written backward pass through time.

import type { OpCache, TrainOp } from '../kit/ops.ts'
import type { BiScanLayer } from '../types.ts'
import { biScanTensors, scanToken } from './biscan.ts'

function cached(cache: OpCache, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`biScan backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

// Reusable double-precision scratch buffers for synchronous backward passes.
let dxScratch = new Float64Array(0)
let dzGateScratch = new Float64Array(0)
let dzCandScratch = new Float64Array(0)
let rowScratch = new Float64Array(0)

function accumulateLinear(
  w: Float32Array,
  grads: Float32Array,
  x: Float32Array | Int32Array,
  dz: Float64Array,
  dx: Float64Array,
  weight: number,
  bias: number,
  n: number,
  size: number,
  inWidth: number,
): void {
  const row = rowScratch
  for (let d = 0; d < size; d++) {
    let biasSum = 0
    for (let t = 0; t < n; t++) {
      const dzVal = dz[t * size + d]!
      biasSum += dzVal
      const xRow = t * inWidth
      for (let i = 0; i < inWidth; i++) row[i] = row[i]! + dzVal * x[xRow + i]!
    }
    grads[bias + d] = grads[bias + d]! + biasSum
    const wRow = weight + d * inWidth
    for (let i = 0; i < inWidth; i++) {
      grads[wRow + i] = grads[wRow + i]! + row[i]!
      row[i] = 0
    }
  }
  for (let t = 0; t < n; t++) {
    const dxRow = t * inWidth
    const dzRow = t * size
    for (let d = 0; d < size; d++) {
      const dzVal = dz[dzRow + d]!
      const wRow = weight + d * inWidth
      for (let i = 0; i < inWidth; i++) dx[dxRow + i] = dx[dxRow + i]! + w[wRow + i]! * dzVal
    }
  }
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
    const dxLen = n * inWidth
    const dzLen = n * size
    if (dxScratch.length < dxLen) dxScratch = new Float64Array(dxLen)
    if (dzGateScratch.length < dzLen) dzGateScratch = new Float64Array(dzLen)
    if (dzCandScratch.length < dzLen) dzCandScratch = new Float64Array(dzLen)
    if (rowScratch.length < inWidth) rowScratch = new Float64Array(inWidth)
    const dx = dxScratch
    dx.fill(0, 0, dxLen)
    const dzGate = dzGateScratch
    const dzCandidate = dzCandScratch

    const dirs = biScanTensors(op)
    for (let direction = 0; direction < 2; direction++) {
      const tensors = dirs[direction]!
      const column = direction * size
      // Gradients before the sigmoid and the tanh, per token and channel of this direction.
      for (let d = 0; d < size; d++) {
        // The direction is undone in reverse: the forward one right to left, the backward one left to right.
        let carry = 0
        for (let step = n - 1; step >= 0; step--) {
          const t = scanToken(direction, step, n)
          const k = t * outWidth + column + d
          const previous = step === 0 ? 0 : y[scanToken(direction, step - 1, n) * outWidth + column + d]!
          const g = gate[k]!
          const u = squashed[k]!
          const dState = dy[k]! + carry
          const dzAt = t * size + d
          dzGate[dzAt] = dState * (previous - u) * g * (1 - g)
          dzCandidate[dzAt] = dState * (1 - g) * (1 - u * u)
          carry = dState * g
        }
      }

      accumulateLinear(w, grads, x, dzGate, dx, tensors.gateWeight, tensors.gateBias, n, size, inWidth)
      accumulateLinear(w, grads, x, dzCandidate, dx, tensors.candidateWeight, tensors.candidateBias, n, size, inWidth)
    }

    const out = new Float32Array(dxLen)
    for (let k = 0; k < dxLen; k++) out[k] = dx[k]!
    return out
  },
}
