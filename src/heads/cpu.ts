// CPU forward passes, scoring and decode for every head, kept separate from the WGSL templates so bundlers drop
// WebGPU shaders from CPU-only initial bundles. The head modules (`tag.ts`, `pooled.ts`, `retrieve.ts`) re-export
// these alongside their WGSL templates.

import { engineError } from '../load-errors.ts'
import type { HeadForwardOp, OpCache, OpInput } from '../kit/ops.ts'
import type { OpPlan, PooledClassHead, PooledValuesHead, RetrieveHead, RetrieveMatch, TagHead } from '../types.ts'

export type PooledHead = PooledClassHead | PooledValuesHead

export const tagForward: HeadForwardOp<TagHead>['forward'] = (op, w, x, n, cache, out) => {
  const { inWidth, outWidth } = op
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) throw new Error(`tag op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  const weight = weightTensor.offset
  const bias = biasTensor.offset
  const needed = n * outWidth
  const logits = cache === undefined && out !== undefined && out.length >= needed ? out : new Float32Array(needed)
  const outLimit = outWidth - 3
  const stride2 = inWidth * 2
  const stride3 = inWidth * 3
  for (let t = 0; t < n; t++) {
    const xRow = t * inWidth
    const lRow = t * outWidth
    let l = 0
    for (; l < outLimit; l += 4) {
      const wRow0 = weight + l * inWidth
      const wRow1 = wRow0 + inWidth
      const wRow2 = wRow0 + stride2
      const wRow3 = wRow0 + stride3
      let z0 = w[bias + l]!
      let z1 = w[bias + l + 1]!
      let z2 = w[bias + l + 2]!
      let z3 = w[bias + l + 3]!
      for (let i = 0; i < inWidth; i++) {
        const xv = x[xRow + i]!
        z0 += w[wRow0 + i]! * xv
        z1 += w[wRow1 + i]! * xv
        z2 += w[wRow2 + i]! * xv
        z3 += w[wRow3 + i]! * xv
      }
      logits[lRow + l] = z0
      logits[lRow + l + 1] = z1
      logits[lRow + l + 2] = z2
      logits[lRow + l + 3] = z3
    }
    for (; l < outWidth; l++) {
      const wRow = weight + l * inWidth
      let z = w[bias + l]!
      for (let i = 0; i < inWidth; i++) z += w[wRow + i]! * x[xRow + i]!
      logits[lRow + l] = z
    }
  }
  if (cache) cache.set('x', x)
  return logits
}

export const tagDecode: HeadForwardOp<TagHead>['decode'] = (head, logits, n) => {
  const labels = head.labels
  const width = labels.length
  if (logits.length < n * width) throw new RangeError(`expected ${n * width} logits, got ${logits.length}`)
  const tags: string[] = []
  for (let t = 0; t < n; t++) {
    const base = t * width
    let best = 0
    let bestVal = logits[base]!
    for (let l = 1; l < width; l++) {
      const val = logits[base + l]!
      if (val > bestVal) {
        bestVal = val
        best = l
      }
    }
    tags.push(labels[best]!)
  }
  return tags
}

/**
 * Mean then max over `n` tokens of `x` [n, inWidth]: `2 * inWidth` values, and for each channel the token that holds
 * the max (the first such token on a tie, -1 when `n` is 0). Means accumulate in doubles and are stored as float32.
 */
export function pool(
  x: ArrayLike<number>,
  n: number,
  inWidth: number,
): { readonly pooled: Float32Array; readonly argmax: Int32Array } {
  const pooled = new Float32Array(2 * inWidth)
  const argmax = new Int32Array(inWidth).fill(-1)
  if (n === 0) return { pooled, argmax }
  for (let i = 0; i < inWidth; i++) {
    let sum = 0
    let best = 0
    let max = Number.NEGATIVE_INFINITY
    for (let t = 0; t < n; t++) {
      const value = x[t * inWidth + i] ?? 0
      sum += value
      if (value > max) {
        max = value
        best = t
      }
    }
    pooled[i] = sum / n
    pooled[inWidth + i] = max
    argmax[i] = best
  }
  return { pooled, argmax }
}

// Reusable scratch for uncached poolLinear inference so CPU runs avoid allocating per call.
let poolScratch = new Float32Array(0)

function fillPooledOnly(x: OpInput, n: number, inWidth: number, out: Float32Array): void {
  if (n === 0) {
    out.fill(0, 0, 2 * inWidth)
    return
  }
  for (let i = 0; i < inWidth; i++) {
    let sum = 0
    let max = Number.NEGATIVE_INFINITY
    for (let t = 0; t < n; t++) {
      const value = x[t * inWidth + i]!
      sum += value
      if (value > max) max = value
    }
    out[i] = sum / n
    out[inWidth + i] = max
  }
}

/** Mean and max pool over the tokens, then `logits = W pooled + b`: `op.outWidth` values. */
export function poolLinear(
  op: OpPlan,
  w: Float32Array,
  x: OpInput,
  n: number,
  cache?: OpCache,
  out?: Float32Array,
): Float32Array {
  const { inWidth, outWidth } = op
  const width = 2 * inWidth
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) {
    throw new Error(`${op.spec.kind} op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const weight = weightTensor.offset
  const bias = biasTensor.offset
  let vector: Float32Array
  if (cache) {
    const { pooled, argmax } = pool(x, n, inWidth)
    vector = pooled
    cache.set('pooled', pooled)
    cache.set('argmax', argmax)
  } else {
    if (poolScratch.length < width) poolScratch = new Float32Array(width)
    vector = poolScratch
    fillPooledOnly(x, n, inWidth, vector)
  }
  const logits = cache === undefined && out !== undefined && out.length >= outWidth ? out : new Float32Array(outWidth)
  const outLimit = outWidth - 3
  const stride2 = width * 2
  const stride3 = width * 3
  let o = 0
  for (; o < outLimit; o += 4) {
    const wRow0 = weight + o * width
    const wRow1 = wRow0 + width
    const wRow2 = wRow0 + stride2
    const wRow3 = wRow0 + stride3
    let z0 = w[bias + o]!
    let z1 = w[bias + o + 1]!
    let z2 = w[bias + o + 2]!
    let z3 = w[bias + o + 3]!
    for (let j = 0; j < width; j++) {
      const vj = vector[j]!
      z0 += w[wRow0 + j]! * vj
      z1 += w[wRow1 + j]! * vj
      z2 += w[wRow2 + j]! * vj
      z3 += w[wRow3 + j]! * vj
    }
    logits[o] = z0
    logits[o + 1] = z1
    logits[o + 2] = z2
    logits[o + 3] = z3
  }
  for (; o < outWidth; o++) {
    const wRow = weight + o * width
    let z = w[bias + o]!
    for (let j = 0; j < width; j++) z += w[wRow + j]! * vector[j]!
    logits[o] = z
  }
  return logits
}

export const pooledDecode: HeadForwardOp<PooledHead>['decode'] = (head, logits) => {
  if ('outputs' in head) {
    if (logits.length < head.outputs) throw new RangeError(`expected ${head.outputs} logits, got ${logits.length}`)
    return Array.from(logits.subarray(0, head.outputs))
  }
  const width = head.labels.length
  if (logits.length < width) throw new RangeError(`expected ${width} logits, got ${logits.length}`)
  let best = 0
  for (let l = 1; l < width; l++) if ((logits[l] ?? 0) > (logits[best] ?? 0)) best = l
  return head.labels[best] ?? ''
}

/** The ids of a table, or `RUN_TABLE_MISSING` when a retrieve head has none to name its rows with. */
export function tableIds(ids: readonly string[] | undefined): readonly string[] {
  if (ids === undefined || ids.length === 0) {
    throw engineError('RUN_TABLE_MISSING', 'a retrieve head has no table rows to score the input against')
  }
  return ids
}

/**
 * The score step, forward: one dot product per table row, `query` [size] against `table` [rows, size]. Sums
 * accumulate in doubles and each score is stored as float32, as every op does.
 */
export function scoreRows(
  query: ArrayLike<number>,
  table: ArrayLike<number>,
  rows: number,
  size: number,
): Float32Array {
  if (query.length < size) throw new RangeError(`expected a query of ${size} values, got ${query.length}`)
  if (table.length < rows * size) throw new RangeError(`expected ${rows * size} table values, got ${table.length}`)
  const scores = new Float32Array(rows)
  const rowLimit = rows - 3
  const stride2 = size * 2
  const stride3 = size * 3
  let r = 0
  for (; r < rowLimit; r += 4) {
    const row0 = r * size
    const row1 = row0 + size
    const row2 = row0 + stride2
    const row3 = row0 + stride3
    let s0 = 0
    let s1 = 0
    let s2 = 0
    let s3 = 0
    for (let i = 0; i < size; i++) {
      const q = query[i] ?? 0
      s0 += q * (table[row0 + i] ?? 0)
      s1 += q * (table[row1 + i] ?? 0)
      s2 += q * (table[row2 + i] ?? 0)
      s3 += q * (table[row3 + i] ?? 0)
    }
    scores[r] = s0
    scores[r + 1] = s1
    scores[r + 2] = s2
    scores[r + 3] = s3
  }
  for (; r < rows; r++) {
    let sum = 0
    const row = r * size
    for (let i = 0; i < size; i++) sum += (query[i] ?? 0) * (table[row + i] ?? 0)
    scores[r] = sum
  }
  return scores
}

/** Every row as `{ id, score }`, the highest score first, table order on a tie. */
export function rankRows(ids: readonly string[], scores: ArrayLike<number>): RetrieveMatch[] {
  if (scores.length !== ids.length) throw new RangeError(`expected ${ids.length} scores, got ${scores.length}`)
  // `toSorted` is stable, so rows with equal scores keep table order.
  return ids.map((id, index) => ({ id, score: scores[index] ?? 0 })).toSorted((a, b) => b.score - a.score)
}

export const retrieveDecode: HeadForwardOp<RetrieveHead>['decode'] = (_head, logits, _n, ids) =>
  rankRows(tableIds(ids), logits)
