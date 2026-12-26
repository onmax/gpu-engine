// CPU forward passes for every layer in the catalog, kept separate from the WGSL templates so bundlers drop WebGPU
// shaders from CPU-only initial bundles. The layer modules (`embed.ts`, `conv.ts`, `biscan.ts`, `dense.ts`) attach
// these to their `ForwardOp` objects alongside their WGSL templates.

import type { ForwardOp, OpCache, OpInput } from '../kit/ops.ts'
import type { BiScanLayer, ConvLayer, DenseLayer, EmbedLayer } from '../types.ts'

/** Where an op writes: the caller's buffer, or a new array when it has none, it is too short or a cache keeps it. */
export const outputFor = (size: number, cache?: OpCache, out?: Float32Array): Float32Array =>
  cache === undefined && out !== undefined && out.length >= size ? out : new Float32Array(size)

// Reusable valid-row offset scratch so embed inference avoids per-run allocations and intermediate Float64Array passes.
let embedOffsets = new Int32Array(32)

export const embedForward: ForwardOp<EmbedLayer>['forward'] = (
  op,
  w,
  x,
  n,
  cache,
  out,
  changed = { from: 0, to: n },
) => {
  const { inWidth: slots, outWidth: size } = op
  const tableTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!tableTensor || !biasTensor) {
    throw new Error(`embed op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const table = tableTensor.offset
  const bias = biasTensor.offset
  const rows = tableTensor.shape[0] ?? 0
  const needed = n * size
  const y = outputFor(needed, cache, out)
  if (embedOffsets.length < slots) embedOffsets = new Int32Array(slots)
  const offsets = embedOffsets
  for (let t = changed.from; t < changed.to; t++) {
    const xBase = t * slots
    let active = 0
    for (let s = 0; s < slots; s++) {
      const row = x[xBase + s]!
      if (row >= 0 && row < rows) offsets[active++] = table + row * size
    }
    const yBase = t * size
    const a0 = offsets[0]!
    const a1 = offsets[1]!
    const a2 = offsets[2]!
    const a3 = offsets[3]!
    const a4 = offsets[4]!
    if (active === 1) {
      for (let o = 0; o < size; o++) y[yBase + o] = w[bias + o]! + w[a0 + o]!
    } else if (active === 2) {
      for (let o = 0; o < size; o++) y[yBase + o] = w[bias + o]! + w[a0 + o]! + w[a1 + o]!
    } else if (active === 3) {
      for (let o = 0; o < size; o++) y[yBase + o] = w[bias + o]! + w[a0 + o]! + w[a1 + o]! + w[a2 + o]!
    } else if (active === 4) {
      for (let o = 0; o < size; o++) y[yBase + o] = w[bias + o]! + w[a0 + o]! + w[a1 + o]! + w[a2 + o]! + w[a3 + o]!
    } else if (active === 5) {
      for (let o = 0; o < size; o++) {
        y[yBase + o] = w[bias + o]! + w[a0 + o]! + w[a1 + o]! + w[a2 + o]! + w[a3 + o]! + w[a4 + o]!
      }
    } else {
      for (let o = 0; o < size; o++) {
        let sum = w[bias + o]!
        for (let k = 0; k < active; k++) sum += w[offsets[k]! + o]!
        y[yBase + o] = sum
      }
    }
  }
  if (cache) cache.set('rows', x)
  return y
}

export const convForward: ForwardOp<ConvLayer>['forward'] = (op, w, x, n, cache, out, changed = { from: 0, to: n }) => {
  const width = op.inWidth
  const { taps } = op.spec
  const half = (taps - 1) >> 1
  const kernelTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!kernelTensor || !biasTensor) {
    throw new Error(`conv op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const kernel = kernelTensor.offset
  const bias = biasTensor.offset
  const needed = n * width
  const y = outputFor(needed, cache, out)
  // Every token whose window holds a changed token, or crosses the place where tokens were removed.
  changed.from = Math.max(0, changed.from - half)
  changed.to = Math.min(n, changed.to + half)
  const interiorEnd = n - half
  const k1 = kernel + width
  const k2 = k1 + width
  const k3 = k2 + width
  const k4 = k3 + width
  for (let t = changed.from; t < changed.to; t++) {
    const yBase = t * width
    if (t >= half && t < interiorEnd) {
      if (taps === 3) {
        const x0 = yBase - width
        const x2 = yBase + width
        for (let i = 0; i < width; i++) {
          y[yBase + i] = Math.tanh(
            w[bias + i]! + w[kernel + i]! * x[x0 + i]! + w[k1 + i]! * x[yBase + i]! + w[k2 + i]! * x[x2 + i]!,
          )
        }
        continue
      }
      if (taps === 5) {
        const x1 = yBase - width
        const x0 = x1 - width
        const x3 = yBase + width
        const x4 = x3 + width
        for (let i = 0; i < width; i++) {
          y[yBase + i] = Math.tanh(
            w[bias + i]! +
              w[kernel + i]! * x[x0 + i]! +
              w[k1 + i]! * x[x1 + i]! +
              w[k2 + i]! * x[yBase + i]! +
              w[k3 + i]! * x[x3 + i]! +
              w[k4 + i]! * x[x4 + i]!,
          )
        }
        continue
      }
    }
    const jStart = t < half ? half - t : 0
    const jEnd = t + taps - half > n ? n + half - t : taps
    const kStart = kernel + jStart * width
    const xStart = (t + jStart - half) * width
    const count = jEnd - jStart
    for (let i = 0; i < width; i++) {
      let z = w[bias + i]!
      let ko = kStart + i
      let xo = xStart + i
      for (let c = 0; c < count; c++, ko += width, xo += width) z += w[ko]! * x[xo]!
      y[yBase + i] = Math.tanh(z)
    }
  }
  if (cache) {
    cache.set('x', x)
    cache.set('y', y)
  }
  return y
}

export const biScanForward: ForwardOp<BiScanLayer>['forward'] = (
  op,
  w,
  x,
  n,
  cache,
  out,
  changed = { from: 0, to: n },
) => {
  const { inWidth, outWidth } = op
  const size = op.spec.size
  if (op.tensors.length !== 8) throw new Error(`biScan op ${op.index} has ${op.tensors.length} tensors, expected 8`)
  const needed = n * outWidth
  const y = outputFor(needed, cache, out)
  // gate and tanh keep the per-step values the backward pass needs, laid out like the output.
  const gate = cache === undefined ? undefined : new Float32Array(needed)
  const squashed = cache === undefined ? undefined : new Float32Array(needed)
  // Math.fround matches Float32Array store/readback bit for bit, so cached and uncached paths agree identically.
  const scanStep = (zg: number, zc: number, state: number, k: number): number => {
    const g = Math.fround(1 / (1 + Math.exp(-zg)))
    const s = Math.fround(Math.tanh(zc))
    if (gate !== undefined && squashed !== undefined) {
      gate[k] = g
      squashed[k] = s
    }
    const next = Math.fround(g * state + (1 - g) * s)
    y[k] = next
    return next
  }
  const { from, to } = changed
  for (let direction = 0; direction < 2; direction++) {
    // A direction starts at the first changed token it meets, from the state after the step before it.
    const start = direction === 0 ? from : n - to
    const settled = direction === 0 ? to : n - from
    const tBase = direction * 4
    const gateWeightBase = op.tensors[tBase]!.offset
    const gateBiasBase = op.tensors[tBase + 1]!.offset
    const candWeightBase = op.tensors[tBase + 2]!.offset
    const candBiasBase = op.tensors[tBase + 3]!.offset
    const column = direction * size
    const stepDir = direction === 0 ? 1 : -1
    const xStep = stepDir * inWidth
    const yStep = stepDir * outWidth
    const tStart = direction === 0 ? start : n - 1 - start
    const xStartBase = tStart * inWidth
    const yStartBase = tStart * outWidth + column
    // Single-channel scan for the remaining span, the post-settled early-exit tail and an odd final channel.
    const scanTail = (d: number, state: number, step: number): void => {
      const gateRow = gateWeightBase + d * inWidth
      const candRow = candWeightBase + d * inWidth
      const gBias = w[gateBiasBase + d]!
      const cBias = w[candBiasBase + d]!
      const t0 = direction === 0 ? step : n - 1 - step
      let xRow = t0 * inWidth
      let k = t0 * outWidth + column + d
      for (; step < n; step++, xRow += xStep, k += yStep) {
        const kept = y[k]
        let zGate = gBias
        let zCandidate = cBias
        for (let i = 0; i < inWidth; i++) {
          const value = x[xRow + i]!
          zGate += w[gateRow + i]! * value
          zCandidate += w[candRow + i]! * value
        }
        state = scanStep(zGate, zCandidate, state, k)
        if (step >= settled && Object.is(state, kept)) {
          step++
          break
        }
      }
      if (direction === 0) changed.to = Math.max(changed.to, step)
      else changed.from = Math.min(changed.from, n - step)
    }
    const settledLimit = settled - 3
    let d = 0
    for (; d + 1 < size; d += 2) {
      const gRow0 = gateWeightBase + d * inWidth
      const gRow1 = gRow0 + inWidth
      const cRow0 = candWeightBase + d * inWidth
      const cRow1 = cRow0 + inWidth
      const gBias0 = w[gateBiasBase + d]!
      const gBias1 = w[gateBiasBase + d + 1]!
      const cBias0 = w[candBiasBase + d]!
      const cBias1 = w[candBiasBase + d + 1]!
      let k0 = yStartBase + d
      let state0 = start === 0 ? 0 : y[k0 - yStep]!
      let state1 = start === 0 ? 0 : y[k0 - yStep + 1]!
      let x0 = xStartBase
      let step = start
      // Tile 2 channels x 4 tokens across the changed span (16 FMAs per 8 loads) with exact float64 sum order.
      for (; step < settledLimit; step += 4, x0 += xStep * 4, k0 += yStep * 4) {
        const x1 = x0 + xStep
        const x2 = x1 + xStep
        const x3 = x2 + xStep
        let zg00 = gBias0
        let zc00 = cBias0
        let zg01 = gBias0
        let zc01 = cBias0
        let zg02 = gBias0
        let zc02 = cBias0
        let zg03 = gBias0
        let zc03 = cBias0
        let zg10 = gBias1
        let zc10 = cBias1
        let zg11 = gBias1
        let zc11 = cBias1
        let zg12 = gBias1
        let zc12 = cBias1
        let zg13 = gBias1
        let zc13 = cBias1
        for (let i = 0; i < inWidth; i++) {
          const wg0 = w[gRow0 + i]!
          const wc0 = w[cRow0 + i]!
          const wg1 = w[gRow1 + i]!
          const wc1 = w[cRow1 + i]!
          const v0 = x[x0 + i]!
          const v1 = x[x1 + i]!
          const v2 = x[x2 + i]!
          const v3 = x[x3 + i]!
          zg00 += wg0 * v0
          zc00 += wc0 * v0
          zg01 += wg0 * v1
          zc01 += wc0 * v1
          zg02 += wg0 * v2
          zc02 += wc0 * v2
          zg03 += wg0 * v3
          zc03 += wc0 * v3
          zg10 += wg1 * v0
          zc10 += wc1 * v0
          zg11 += wg1 * v1
          zc11 += wc1 * v1
          zg12 += wg1 * v2
          zc12 += wc1 * v2
          zg13 += wg1 * v3
          zc13 += wc1 * v3
        }
        const k1 = k0 + yStep
        const k2 = k1 + yStep
        const k3 = k2 + yStep
        state0 = scanStep(zg00, zc00, state0, k0)
        state0 = scanStep(zg01, zc01, state0, k1)
        state0 = scanStep(zg02, zc02, state0, k2)
        state0 = scanStep(zg03, zc03, state0, k3)
        state1 = scanStep(zg10, zc10, state1, k0 + 1)
        state1 = scanStep(zg11, zc11, state1, k1 + 1)
        state1 = scanStep(zg12, zc12, state1, k2 + 1)
        state1 = scanStep(zg13, zc13, state1, k3 + 1)
      }
      scanTail(d, state0, step)
      scanTail(d + 1, state1, step)
    }
    if (d < size) {
      const k0 = yStartBase + d
      scanTail(d, start === 0 ? 0 : y[k0 - yStep]!, start)
    }
  }
  if (cache && gate !== undefined && squashed !== undefined) {
    cache.set('x', x)
    cache.set('gate', gate)
    cache.set('tanh', squashed)
    cache.set('y', y)
  }
  return y
}

const applyAct = (z: number, act: 0 | 1 | 2): number => (act === 1 ? (z > 0 ? z : 0) : act === 2 ? Math.tanh(z) : z)

function store4(y: Float32Array, at: number, z0: number, z1: number, z2: number, z3: number, act: 0 | 1 | 2): void {
  y[at] = applyAct(z0, act)
  y[at + 1] = applyAct(z1, act)
  y[at + 2] = applyAct(z2, act)
  y[at + 3] = applyAct(z3, act)
}

/**
 * `y[t, o] = act(b[o] + sum_i W[o, i] * x[t, i])` for `t` in `[from, to)`, tiled 4 tokens by 4 outputs so each weight
 * and input load feeds 4 multiply-adds while keeping exact `i = 0..inWidth-1` float64 accumulation order.
 */
export function matmulBias(
  w: Float32Array,
  weight: number,
  bias: number,
  x: OpInput,
  y: Float32Array,
  from: number,
  to: number,
  inWidth: number,
  outWidth: number,
  act: 0 | 1 | 2,
): void {
  const tLimit = to - 3
  const oLimit = outWidth - 3
  let t = from
  for (; t < tLimit; t += 4) {
    const x0 = t * inWidth
    const x1 = x0 + inWidth
    const x2 = x1 + inWidth
    const x3 = x2 + inWidth
    const y0 = t * outWidth
    const y1 = y0 + outWidth
    const y2 = y1 + outWidth
    const y3 = y2 + outWidth
    let o = 0
    for (; o < oLimit; o += 4) {
      const w0 = weight + o * inWidth
      const w1 = w0 + inWidth
      const w2 = w1 + inWidth
      const w3 = w2 + inWidth
      const b0 = w[bias + o]!
      const b1 = w[bias + o + 1]!
      const b2 = w[bias + o + 2]!
      const b3 = w[bias + o + 3]!
      let z00 = b0
      let z01 = b1
      let z02 = b2
      let z03 = b3
      let z10 = b0
      let z11 = b1
      let z12 = b2
      let z13 = b3
      let z20 = b0
      let z21 = b1
      let z22 = b2
      let z23 = b3
      let z30 = b0
      let z31 = b1
      let z32 = b2
      let z33 = b3
      for (let i = 0; i < inWidth; i++) {
        const wv0 = w[w0 + i]!
        const wv1 = w[w1 + i]!
        const wv2 = w[w2 + i]!
        const wv3 = w[w3 + i]!
        const xv0 = x[x0 + i]!
        const xv1 = x[x1 + i]!
        const xv2 = x[x2 + i]!
        const xv3 = x[x3 + i]!
        z00 += wv0 * xv0
        z01 += wv1 * xv0
        z02 += wv2 * xv0
        z03 += wv3 * xv0
        z10 += wv0 * xv1
        z11 += wv1 * xv1
        z12 += wv2 * xv1
        z13 += wv3 * xv1
        z20 += wv0 * xv2
        z21 += wv1 * xv2
        z22 += wv2 * xv2
        z23 += wv3 * xv2
        z30 += wv0 * xv3
        z31 += wv1 * xv3
        z32 += wv2 * xv3
        z33 += wv3 * xv3
      }
      store4(y, y0 + o, z00, z01, z02, z03, act)
      store4(y, y1 + o, z10, z11, z12, z13, act)
      store4(y, y2 + o, z20, z21, z22, z23, act)
      store4(y, y3 + o, z30, z31, z32, z33, act)
    }
    for (; o < outWidth; o++) {
      const wRow = weight + o * inWidth
      const b = w[bias + o]!
      let z0 = b
      let z1 = b
      let z2 = b
      let z3 = b
      for (let i = 0; i < inWidth; i++) {
        const wv = w[wRow + i]!
        z0 += wv * x[x0 + i]!
        z1 += wv * x[x1 + i]!
        z2 += wv * x[x2 + i]!
        z3 += wv * x[x3 + i]!
      }
      y[y0 + o] = applyAct(z0, act)
      y[y1 + o] = applyAct(z1, act)
      y[y2 + o] = applyAct(z2, act)
      y[y3 + o] = applyAct(z3, act)
    }
  }
  for (; t < to; t++) {
    const xRow = t * inWidth
    const yRow = t * outWidth
    for (let o = 0; o < outWidth; o++) {
      const wRow = weight + o * inWidth
      let z = w[bias + o]!
      for (let i = 0; i < inWidth; i++) z += w[wRow + i]! * x[xRow + i]!
      y[yRow + o] = applyAct(z, act)
    }
  }
}

export const denseForward: ForwardOp<DenseLayer>['forward'] = (
  op,
  w,
  x,
  n,
  cache,
  out,
  changed = { from: 0, to: n },
) => {
  const { inWidth, outWidth } = op
  const { activation } = op.spec
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) {
    throw new Error(`dense op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const y = outputFor(n * outWidth, cache, out)
  const act = activation === 'relu' ? 1 : activation === 'tanh' ? 2 : 0
  matmulBias(w, weightTensor.offset, biasTensor.offset, x, y, changed.from, changed.to, inWidth, outWidth, act)
  if (cache) {
    cache.set('x', x)
    cache.set('y', y)
  }
  return y
}
