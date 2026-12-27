// CPU forward passes for every layer in the catalog, kept separate from the WGSL templates so bundlers drop WebGPU
// shaders from CPU-only initial bundles. The layer modules (`embed.ts`, `conv.ts`, `biscan.ts`, `dense.ts`) attach
// these to their `ForwardOp` objects alongside their WGSL templates.

import type { ForwardOp, OpCache, OpInput } from '../kit/ops.ts'
import type { BiScanLayer, ConvLayer, DenseLayer, EmbedLayer, TagHead } from '../types.ts'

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
    for (let o = 0; o < size; o++) {
      let sum = w[bias + o]!
      for (let k = 0; k < active; k++) sum += w[offsets[k]! + o]!
      y[yBase + o] = sum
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
  for (let t = changed.from; t < changed.to; t++) {
    const yBase = t * width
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

// Four tokens of gate and candidate projections. Keep doubles until the nonlinearities.
let projections = new Float64Array(0)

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
    // Project complete tiles only inside the changed span. Outside it each channel can settle independently.
    const tileWidth = 4 * size
    if (projections.length < 2 * tileWidth) projections = new Float64Array(2 * tileWidth)
    let step = start
    for (; step + 4 <= settled; step += 4) {
      const first = direction === 0 ? step : n - step - 4
      matmulBias(w, gateWeightBase, gateBiasBase, x, projections, first, first + 4, inWidth, size, 0, 0)
      matmulBias(w, candWeightBase, candBiasBase, x, projections, first, first + 4, inWidth, size, 0, tileWidth)
      for (let j = 0; j < 4; j++) {
        const row = direction === 0 ? j : 3 - j
        let k = (first + row) * outWidth + column
        for (let d = 0; d < size; d++, k++) {
          const at = row * size + d
          scanStep(projections[at]!, projections[tileWidth + at]!, step + j === 0 ? 0 : y[k - yStep]!, k)
        }
      }
    }
    const t0 = direction === 0 ? step : n - 1 - step
    for (let d = 0; d < size; d++) {
      const gateRow = gateWeightBase + d * inWidth
      const candRow = candWeightBase + d * inWidth
      const gBias = w[gateBiasBase + d]!
      const cBias = w[candBiasBase + d]!
      let xRow = t0 * inWidth
      let k = t0 * outWidth + column + d
      let state = step === 0 ? 0 : y[k - yStep]!
      let end = step
      for (; end < n; end++, xRow += xStep, k += yStep) {
        const kept = y[k]
        let zGate = gBias
        let zCandidate = cBias
        for (let i = 0; i < inWidth; i++) {
          const value = x[xRow + i]!
          zGate += w[gateRow + i]! * value
          zCandidate += w[candRow + i]! * value
        }
        state = scanStep(zGate, zCandidate, state, k)
        if (end >= settled && Object.is(state, kept)) {
          end++
          break
        }
      }
      if (direction === 0) changed.to = Math.max(changed.to, end)
      else changed.from = Math.min(changed.from, n - end)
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

/**
 * `y[t, o] = act(b[o] + sum_i W[o, i] * x[t, i])` for `t` in `[from, to)`, tiled across four tokens so each weight
 * feeds four multiply-adds while keeping exact `i = 0..inWidth-1` float64 accumulation order.
 */
export function matmulBias(
  w: Float32Array,
  weight: number,
  bias: number,
  x: OpInput,
  y: Float32Array | Float64Array,
  from: number,
  to: number,
  inWidth: number,
  outWidth: number,
  act: 0 | 1 | 2,
  outputStart = from * outWidth,
): void {
  const tLimit = to - 3
  let t = from
  for (; t < tLimit; t += 4) {
    const x0 = t * inWidth
    const x1 = x0 + inWidth
    const x2 = x1 + inWidth
    const x3 = x2 + inWidth
    const y0 = outputStart + (t - from) * outWidth
    const y1 = y0 + outWidth
    const y2 = y1 + outWidth
    const y3 = y2 + outWidth
    for (let o = 0; o < outWidth; o++) {
      const wRow = weight + o * inWidth
      const b = w[bias + o]!
      let z0 = b
      let z1 = b
      let z2 = b
      let z3 = b
      for (let i = 0; i < inWidth; i++) {
        const v = w[wRow + i]!
        z0 += v * x[x0 + i]!
        z1 += v * x[x1 + i]!
        z2 += v * x[x2 + i]!
        z3 += v * x[x3 + i]!
      }
      y[y0 + o] = applyAct(z0, act)
      y[y1 + o] = applyAct(z1, act)
      y[y2 + o] = applyAct(z2, act)
      y[y3 + o] = applyAct(z3, act)
    }
  }
  for (; t < to; t++) {
    const xRow = t * inWidth
    const yRow = outputStart + (t - from) * outWidth
    for (let o = 0; o < outWidth; o++) {
      const wRow = weight + o * inWidth
      let z = w[bias + o]!
      for (let i = 0; i < inWidth; i++) z += w[wRow + i]! * x[xRow + i]!
      y[yRow + o] = applyAct(z, act)
    }
  }
}

export const denseForward: ForwardOp<DenseLayer | TagHead>['forward'] = (
  op,
  w,
  x,
  n,
  cache,
  out,
  changed = { from: 0, to: n },
) => {
  const { inWidth, outWidth } = op
  const activation = op.spec.kind === 'dense' ? op.spec.activation : 'none'
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) {
    throw new Error(`${op.spec.kind} op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const y = outputFor(n * outWidth, cache, out)
  const act = activation === 'relu' ? 1 : activation === 'tanh' ? 2 : 0
  matmulBias(w, weightTensor.offset, biasTensor.offset, x, y, changed.from, changed.to, inWidth, outWidth, act)
  if (cache) {
    cache.set('x', x)
    if (op.spec.kind === 'dense') cache.set('y', y)
  }
  return y
}
