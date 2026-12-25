// CPU forward passes for every layer in the catalog, kept separate from the WGSL templates so bundlers drop WebGPU
// shaders from CPU-only initial bundles. The layer modules (`embed.ts`, `conv.ts`, `biscan.ts`, `dense.ts`) attach
// these to their `ForwardOp` objects alongside their WGSL templates.

import type { ForwardOp } from '../kit/ops.ts'
import type { BiScanLayer, ConvLayer, DenseLayer, EmbedLayer } from '../types.ts'

// Reusable double-precision accumulator so embed inference avoids allocating a Float64Array per run.
let embedSum = new Float64Array(32)

export const embedForward: ForwardOp<EmbedLayer>['forward'] = (op, w, x, n, cache, out, changed) => {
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
  const y = cache === undefined && out !== undefined && out.length >= needed ? out : new Float32Array(needed)
  if (embedSum.length < size) embedSum = new Float64Array(size)
  const sum = embedSum
  const from = changed === undefined ? 0 : changed.from
  const to = changed === undefined ? n : changed.to
  for (let t = from; t < to; t++) {
    for (let o = 0; o < size; o++) sum[o] = w[bias + o]!
    const xBase = t * slots
    for (let s = 0; s < slots; s++) {
      const row = x[xBase + s]!
      if (row < 0 || row >= rows) continue
      const at = table + row * size
      for (let o = 0; o < size; o++) sum[o] = sum[o]! + w[at + o]!
    }
    const yBase = t * size
    for (let o = 0; o < size; o++) y[yBase + o] = sum[o]!
  }
  if (cache) cache.set('rows', x)
  return y
}

export const convForward: ForwardOp<ConvLayer>['forward'] = (op, w, x, n, cache, out, changed) => {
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
  const y = cache === undefined && out !== undefined && out.length >= needed ? out : new Float32Array(needed)
  if (changed !== undefined) {
    // Every token whose window holds a changed token, or crosses the place where tokens were removed.
    changed.from = Math.max(0, changed.from - half)
    changed.to = Math.min(n, changed.to + half)
  }
  const from = changed === undefined ? 0 : changed.from
  const to = changed === undefined ? n : changed.to
  for (let t = from; t < to; t++) {
    const yBase = t * width
    const jStart = t < half ? half - t : 0
    const jEnd = t + taps - half > n ? n + half - t : taps
    for (let i = 0; i < width; i++) {
      let z = w[bias + i]!
      for (let j = jStart; j < jEnd; j++) {
        z += w[kernel + j * width + i]! * x[(t + j - half) * width + i]!
      }
      y[yBase + i] = Math.tanh(z)
    }
  }
  if (cache) {
    cache.set('x', x)
    cache.set('y', y)
  }
  return y
}

export const biScanForward: ForwardOp<BiScanLayer>['forward'] = (op, w, x, n, cache, out, changed) => {
  const { inWidth, outWidth } = op
  const size = op.spec.size
  if (op.tensors.length !== 8) throw new Error(`biScan op ${op.index} has ${op.tensors.length} tensors, expected 8`)
  const needed = n * outWidth
  const y = cache === undefined && out !== undefined && out.length >= needed ? out : new Float32Array(needed)
  // gate and tanh keep the per-step values the backward pass needs, laid out like the output.
  const gate = cache === undefined ? undefined : new Float32Array(needed)
  const squashed = cache === undefined ? undefined : new Float32Array(needed)
  const from = changed === undefined ? 0 : changed.from
  const to = changed === undefined ? n : changed.to
  let first = from
  let end = to
  for (let direction = 0; direction < 2; direction++) {
    // A direction starts at the first changed token it meets, from the state it had before it.
    const start = direction === 0 ? from : n - to
    const settled = direction === 0 ? to : n - from
    const before = (direction === 0 ? from - 1 : to) * outWidth
    const tBase = direction * 4
    const gateWeightBase = op.tensors[tBase]!.offset
    const gateBiasBase = op.tensors[tBase + 1]!.offset
    const candWeightBase = op.tensors[tBase + 2]!.offset
    const candBiasBase = op.tensors[tBase + 3]!.offset
    const column = direction * size
    for (let d = 0; d < size; d++) {
      const gateRow = gateWeightBase + d * inWidth
      const candidateRow = candWeightBase + d * inWidth
      const gBias = w[gateBiasBase + d]!
      const cBias = w[candBiasBase + d]!
      let state = start === 0 ? 0 : y[before + column + d]!
      let step = start
      // One stretch up to the end of the changed tokens, the whole input in an ordinary pass. Past it the inputs are the
      // previous run's, so go one token at a time: once the state has the kept bits (0 and -0 differ), so has the rest.
      for (let stop = settled; ; stop++) {
        const last = (direction === 0 ? stop - 1 : n - stop) * outWidth + column + d
        const kept = stop === settled ? undefined : y[last]
        for (; step < stop; step++) {
          const t = direction === 0 ? step : n - 1 - step
          const xRow = t * inWidth
          let zGate = gBias
          let zCandidate = cBias
          for (let i = 0; i < inWidth; i++) {
            const value = x[xRow + i]!
            zGate += w[gateRow + i]! * value
            zCandidate += w[candidateRow + i]! * value
          }
          // Math.fround matches Float32Array store/readback bit for bit, so cached and uncached paths agree identically.
          const g = Math.fround(1 / (1 + Math.exp(-zGate)))
          const s = Math.fround(Math.tanh(zCandidate))
          const k = t * outWidth + column + d
          if (gate !== undefined && squashed !== undefined) {
            gate[k] = g
            squashed[k] = s
          }
          state = Math.fround(g * state + (1 - g) * s)
          y[k] = state
        }
        if (kept !== undefined && Object.is(state, kept)) {
          step--
          break
        }
        if (stop === n) break
      }
      if (direction === 0) end = Math.max(end, step)
      else first = Math.min(first, n - step)
    }
  }
  if (changed !== undefined) {
    changed.from = first
    changed.to = end
  }
  if (cache && gate !== undefined && squashed !== undefined) {
    cache.set('x', x)
    cache.set('gate', gate)
    cache.set('tanh', squashed)
    cache.set('y', y)
  }
  return y
}

export const denseForward: ForwardOp<DenseLayer>['forward'] = (op, w, x, n, cache, out, changed) => {
  const { inWidth, outWidth } = op
  const { activation } = op.spec
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) {
    throw new Error(`dense op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const weight = weightTensor.offset
  const bias = biasTensor.offset
  const needed = n * outWidth
  const y = cache === undefined && out !== undefined && out.length >= needed ? out : new Float32Array(needed)
  const act = activation === 'relu' ? 1 : activation === 'tanh' ? 2 : 0
  const outLimit = outWidth - 3
  const stride2 = inWidth * 2
  const stride3 = inWidth * 3
  const from = changed === undefined ? 0 : changed.from
  const to = changed === undefined ? n : changed.to
  for (let t = from; t < to; t++) {
    const xRow = t * inWidth
    const yRow = t * outWidth
    let o = 0
    for (; o < outLimit; o += 4) {
      const wRow0 = weight + o * inWidth
      const wRow1 = wRow0 + inWidth
      const wRow2 = wRow0 + stride2
      const wRow3 = wRow0 + stride3
      let z0 = w[bias + o]!
      let z1 = w[bias + o + 1]!
      let z2 = w[bias + o + 2]!
      let z3 = w[bias + o + 3]!
      for (let i = 0; i < inWidth; i++) {
        const xv = x[xRow + i]!
        z0 += w[wRow0 + i]! * xv
        z1 += w[wRow1 + i]! * xv
        z2 += w[wRow2 + i]! * xv
        z3 += w[wRow3 + i]! * xv
      }
      if (act === 1) {
        y[yRow + o] = z0 > 0 ? z0 : 0
        y[yRow + o + 1] = z1 > 0 ? z1 : 0
        y[yRow + o + 2] = z2 > 0 ? z2 : 0
        y[yRow + o + 3] = z3 > 0 ? z3 : 0
      } else if (act === 2) {
        y[yRow + o] = Math.tanh(z0)
        y[yRow + o + 1] = Math.tanh(z1)
        y[yRow + o + 2] = Math.tanh(z2)
        y[yRow + o + 3] = Math.tanh(z3)
      } else {
        y[yRow + o] = z0
        y[yRow + o + 1] = z1
        y[yRow + o + 2] = z2
        y[yRow + o + 3] = z3
      }
    }
    for (; o < outWidth; o++) {
      const wRow = weight + o * inWidth
      let z = w[bias + o]!
      for (let i = 0; i < inWidth; i++) z += w[wRow + i]! * x[xRow + i]!
      y[yRow + o] = act === 1 ? (z > 0 ? z : 0) : act === 2 ? Math.tanh(z) : z
    }
  }
  if (cache) {
    cache.set('x', x)
    cache.set('y', y)
  }
  return y
}
