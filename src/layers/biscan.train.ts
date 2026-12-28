// `biScan` layer: initialisation and hand-written backward pass through time.

import type { OpCache, TrainOp } from '../kit/ops.ts'
import type { BiScanLayer, OpPlan } from '../types.ts'
import { scanOffsets } from './biscan.ts'

/** Offsets of one direction's four tensors in the parameter array. */
interface ScanDirection {
  readonly gateWeight: number
  readonly gateBias: number
  readonly candidateWeight: number
  readonly candidateBias: number
}

/** The forward direction's tensors, then the backward direction's (SPEC.md section 5, Tensors). */
function biScanTensors(op: OpPlan<BiScanLayer>): readonly [ScanDirection, ScanDirection] {
  const offsets = scanOffsets(op)
  const direction = (first: number): ScanDirection => {
    const [gateWeight, gateBias, candidateWeight, candidateBias] = offsets.slice(first, first + 4)
    return {
      gateWeight: gateWeight ?? 0,
      gateBias: gateBias ?? 0,
      candidateWeight: candidateWeight ?? 0,
      candidateBias: candidateBias ?? 0,
    }
  }
  return [direction(0), direction(4)]
}

function cached(cache: OpCache, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`biScan backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

// Reusable double-precision scratch buffers for synchronous backward passes.
let dxScratch = new Float64Array(0)
let dzGateScratch = new Float64Array(0)
let dzCandScratch = new Float64Array(0)

/** Fuses gate and candidate dW/db for one direction, reading each x[t, i..i+3] once in exact t=0..n-1 order. */
function accumulateWeights(
  grads: Float32Array,
  x: Float32Array | Int32Array,
  dzGate: Float64Array,
  dzCand: Float64Array,
  gateWeight: number,
  gateBias: number,
  candWeight: number,
  candBias: number,
  n: number,
  size: number,
  inWidth: number,
): void {
  const inLimit = inWidth - 3
  for (let d = 0; d < size; d++) {
    let gBias = 0
    let cBias = 0
    for (let t = 0; t < n; t++) {
      const at = t * size + d
      gBias += dzGate[at]!
      cBias += dzCand[at]!
    }
    grads[gateBias + d] = grads[gateBias + d]! + gBias
    grads[candBias + d] = grads[candBias + d]! + cBias
    const gRow = gateWeight + d * inWidth
    const cRow = candWeight + d * inWidth
    let i = 0
    for (; i < inLimit; i += 4) {
      let g0 = 0
      let g1 = 0
      let g2 = 0
      let g3 = 0
      let c0 = 0
      let c1 = 0
      let c2 = 0
      let c3 = 0
      for (let t = 0; t < n; t++) {
        const dzAt = t * size + d
        const dg = dzGate[dzAt]!
        const dc = dzCand[dzAt]!
        const xAt = t * inWidth + i
        const x0 = x[xAt]!
        const x1 = x[xAt + 1]!
        const x2 = x[xAt + 2]!
        const x3 = x[xAt + 3]!
        g0 += dg * x0
        g1 += dg * x1
        g2 += dg * x2
        g3 += dg * x3
        c0 += dc * x0
        c1 += dc * x1
        c2 += dc * x2
        c3 += dc * x3
      }
      grads[gRow + i] = grads[gRow + i]! + g0
      grads[gRow + i + 1] = grads[gRow + i + 1]! + g1
      grads[gRow + i + 2] = grads[gRow + i + 2]! + g2
      grads[gRow + i + 3] = grads[gRow + i + 3]! + g3
      grads[cRow + i] = grads[cRow + i]! + c0
      grads[cRow + i + 1] = grads[cRow + i + 1]! + c1
      grads[cRow + i + 2] = grads[cRow + i + 2]! + c2
      grads[cRow + i + 3] = grads[cRow + i + 3]! + c3
    }
    for (; i < inWidth; i++) {
      let gs = 0
      let cs = 0
      for (let t = 0; t < n; t++) {
        const dzAt = t * size + d
        const xv = x[t * inWidth + i]!
        gs += dzGate[dzAt]! * xv
        cs += dzCand[dzAt]! * xv
      }
      grads[gRow + i] = grads[gRow + i]! + gs
      grads[cRow + i] = grads[cRow + i]! + cs
    }
  }
}

/**
 * Accumulates direction 0 dx into `dx` (Float64Array) in exact float64 order: gate d=0..size-1, then cand d=0..size-1.
 */
function accumulateInputFirst(
  w: Float32Array,
  dzGate: Float64Array,
  dzCand: Float64Array,
  dx: Float64Array,
  gateWeight: number,
  candWeight: number,
  n: number,
  size: number,
  inWidth: number,
): void {
  const inLimit = inWidth - 3
  for (let t = 0; t < n; t++) {
    const dxRow = t * inWidth
    const dzRow = t * size
    let i = 0
    for (; i < inLimit; i += 4) {
      let s0 = 0
      let s1 = 0
      let s2 = 0
      let s3 = 0
      for (let d = 0; d < size; d++) {
        const dg = dzGate[dzRow + d]!
        const wAt = gateWeight + d * inWidth + i
        s0 += w[wAt]! * dg
        s1 += w[wAt + 1]! * dg
        s2 += w[wAt + 2]! * dg
        s3 += w[wAt + 3]! * dg
      }
      for (let d = 0; d < size; d++) {
        const dc = dzCand[dzRow + d]!
        const wAt = candWeight + d * inWidth + i
        s0 += w[wAt]! * dc
        s1 += w[wAt + 1]! * dc
        s2 += w[wAt + 2]! * dc
        s3 += w[wAt + 3]! * dc
      }
      dx[dxRow + i] = s0
      dx[dxRow + i + 1] = s1
      dx[dxRow + i + 2] = s2
      dx[dxRow + i + 3] = s3
    }
    for (; i < inWidth; i++) {
      let s = 0
      for (let d = 0; d < size; d++) s += w[gateWeight + d * inWidth + i]! * dzGate[dzRow + d]!
      for (let d = 0; d < size; d++) s += w[candWeight + d * inWidth + i]! * dzCand[dzRow + d]!
      dx[dxRow + i] = s
    }
  }
}

/**
 * Adds direction 1 dx onto `dx` (Float64Array) in exact float64 order and writes rounded results into `out`
 * (Float32Array), keeping both arrays strictly monomorphic.
 */
function accumulateInputSecond(
  w: Float32Array,
  dzGate: Float64Array,
  dzCand: Float64Array,
  dx: Float64Array,
  out: Float32Array,
  gateWeight: number,
  candWeight: number,
  n: number,
  size: number,
  inWidth: number,
): void {
  const inLimit = inWidth - 3
  for (let t = 0; t < n; t++) {
    const dxRow = t * inWidth
    const dzRow = t * size
    let i = 0
    for (; i < inLimit; i += 4) {
      let s0 = dx[dxRow + i]!
      let s1 = dx[dxRow + i + 1]!
      let s2 = dx[dxRow + i + 2]!
      let s3 = dx[dxRow + i + 3]!
      for (let d = 0; d < size; d++) {
        const dg = dzGate[dzRow + d]!
        const wAt = gateWeight + d * inWidth + i
        s0 += w[wAt]! * dg
        s1 += w[wAt + 1]! * dg
        s2 += w[wAt + 2]! * dg
        s3 += w[wAt + 3]! * dg
      }
      for (let d = 0; d < size; d++) {
        const dc = dzCand[dzRow + d]!
        const wAt = candWeight + d * inWidth + i
        s0 += w[wAt]! * dc
        s1 += w[wAt + 1]! * dc
        s2 += w[wAt + 2]! * dc
        s3 += w[wAt + 3]! * dc
      }
      out[dxRow + i] = s0
      out[dxRow + i + 1] = s1
      out[dxRow + i + 2] = s2
      out[dxRow + i + 3] = s3
    }
    for (; i < inWidth; i++) {
      let s = dx[dxRow + i]!
      for (let d = 0; d < size; d++) s += w[gateWeight + d * inWidth + i]! * dzGate[dzRow + d]!
      for (let d = 0; d < size; d++) s += w[candWeight + d * inWidth + i]! * dzCand[dzRow + d]!
      out[dxRow + i] = s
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
    const { inWidth, outWidth, tensors } = op
    if (tensors.length !== 8) throw new Error(`biScan op ${op.index} has ${tensors.length} tensors, expected 8`)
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
    const dx = dxScratch
    const dzGate = dzGateScratch
    const dzCand = dzCandScratch

    // Direction 0 (forward scan undone right to left).
    const fGateWeight = tensors[0]!.offset
    const fGateBias = tensors[1]!.offset
    const fCandWeight = tensors[2]!.offset
    const fCandBias = tensors[3]!.offset
    for (let d = 0; d < size; d++) {
      let carry = 0
      for (let t = n - 1; t >= 0; t--) {
        const k = t * outWidth + d
        const previous = t === 0 ? 0 : y[k - outWidth]!
        const g = gate[k]!
        const u = squashed[k]!
        const dState = dy[k]! + carry
        const dzAt = t * size + d
        dzGate[dzAt] = dState * (previous - u) * g * (1 - g)
        dzCand[dzAt] = dState * (1 - g) * (1 - u * u)
        carry = dState * g
      }
    }
    accumulateWeights(grads, x, dzGate, dzCand, fGateWeight, fGateBias, fCandWeight, fCandBias, n, size, inWidth)
    accumulateInputFirst(w, dzGate, dzCand, dx, fGateWeight, fCandWeight, n, size, inWidth)

    // Direction 1 (backward scan undone left to right).
    const bGateWeight = tensors[4]!.offset
    const bGateBias = tensors[5]!.offset
    const bCandWeight = tensors[6]!.offset
    const bCandBias = tensors[7]!.offset
    const lastToken = n - 1
    for (let d = 0; d < size; d++) {
      let carry = 0
      const col = size + d
      for (let t = 0; t < n; t++) {
        const k = t * outWidth + col
        const previous = t === lastToken ? 0 : y[k + outWidth]!
        const g = gate[k]!
        const u = squashed[k]!
        const dState = dy[k]! + carry
        const dzAt = t * size + d
        dzGate[dzAt] = dState * (previous - u) * g * (1 - g)
        dzCand[dzAt] = dState * (1 - g) * (1 - u * u)
        carry = dState * g
      }
    }
    accumulateWeights(grads, x, dzGate, dzCand, bGateWeight, bGateBias, bCandWeight, bCandBias, n, size, inWidth)
    const out = new Float32Array(dxLen)
    accumulateInputSecond(w, dzGate, dzCand, dx, out, bGateWeight, bCandWeight, n, size, inWidth)
    return out
  },
}
