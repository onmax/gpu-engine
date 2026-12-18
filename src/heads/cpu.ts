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
  for (let t = 0; t < n; t++) {
    const xRow = t * inWidth
    const lRow = t * outWidth
    for (let l = 0; l < outWidth; l++) {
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
  const { pooled: vector, argmax } = pool(x, n, inWidth)
  const logits = cache === undefined && out !== undefined && out.length >= outWidth ? out : new Float32Array(outWidth)
  for (let o = 0; o < outWidth; o++) {
    const wRow = weight + o * width
    let z = w[bias + o]!
    for (let j = 0; j < width; j++) z += w[wRow + j]! * vector[j]!
    logits[o] = z
  }
  if (cache) {
    cache.set('pooled', vector)
    cache.set('argmax', argmax)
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
  for (let r = 0; r < rows; r++) {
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
