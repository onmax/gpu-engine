// CPU forward passes, scoring and decode for every head, kept separate from the WGSL templates so bundlers drop
// WebGPU shaders from CPU-only initial bundles. The head modules (`tag.ts`, `pooled.ts`, `retrieve.ts`) re-export
// these alongside their WGSL templates.

import { matmulBias, outputFor } from '../layers/cpu.ts'
import { engineError } from '../load-errors.ts'
import type { HeadForwardOp, OpCache, OpInput } from '../kit/ops.ts'
import type { OpPlan, PooledClassHead, PooledValuesHead, RetrieveHead, RetrieveMatch, TagHead } from '../types.ts'

export type PooledHead = PooledClassHead | PooledValuesHead

export const tagForward: HeadForwardOp<TagHead>['forward'] = (
  op,
  w,
  x,
  n,
  cache,
  out,
  changed = { from: 0, to: n },
) => {
  const { inWidth, outWidth } = op
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) throw new Error(`tag op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  const logits = outputFor(n * outWidth, cache, out)
  matmulBias(w, weightTensor.offset, biasTensor.offset, x, logits, changed.from, changed.to, inWidth, outWidth, 0)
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

function fillPool(x: ArrayLike<number>, n: number, inWidth: number, out: Float32Array, argmax?: Int32Array): void {
  const limit = inWidth - 3
  let i = 0
  if (x instanceof Float32Array && x.length >= n * inWidth) {
    for (; i < limit; i += 4) {
      let s0 = 0
      let s1 = 0
      let s2 = 0
      let s3 = 0
      let b0 = 0
      let b1 = 0
      let b2 = 0
      let b3 = 0
      let m0 = Number.NEGATIVE_INFINITY
      let m1 = Number.NEGATIVE_INFINITY
      let m2 = Number.NEGATIVE_INFINITY
      let m3 = Number.NEGATIVE_INFINITY
      for (let t = 0, base = i; t < n; t++, base += inWidth) {
        const v0 = x[base]!
        const v1 = x[base + 1]!
        const v2 = x[base + 2]!
        const v3 = x[base + 3]!
        s0 += v0
        if (v0 > m0) {
          m0 = v0
          b0 = t
        }
        s1 += v1
        if (v1 > m1) {
          m1 = v1
          b1 = t
        }
        s2 += v2
        if (v2 > m2) {
          m2 = v2
          b2 = t
        }
        s3 += v3
        if (v3 > m3) {
          m3 = v3
          b3 = t
        }
      }
      out[i] = s0 / n
      out[i + 1] = s1 / n
      out[i + 2] = s2 / n
      out[i + 3] = s3 / n
      out[inWidth + i] = m0
      out[inWidth + i + 1] = m1
      out[inWidth + i + 2] = m2
      out[inWidth + i + 3] = m3
      if (argmax !== undefined) {
        argmax[i] = b0
        argmax[i + 1] = b1
        argmax[i + 2] = b2
        argmax[i + 3] = b3
      }
    }
  }
  for (; i < inWidth; i++) {
    let sum = 0
    let best = 0
    let max = Number.NEGATIVE_INFINITY
    for (let t = 0, base = i; t < n; t++, base += inWidth) {
      const value = x[base] ?? 0
      sum += value
      if (value > max) {
        max = value
        best = t
      }
    }
    out[i] = sum / n
    out[inWidth + i] = max
    if (argmax !== undefined) argmax[i] = best
  }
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
  const argmax = new Int32Array(inWidth)
  if (n === 0) {
    argmax.fill(-1)
    return { pooled, argmax }
  }
  fillPool(x, n, inWidth, pooled, argmax)
  return { pooled, argmax }
}

// Reusable scratch for uncached poolLinear inference so CPU runs avoid allocating per call.
let poolScratch = new Float32Array(0)

function fillPooledOnly(x: OpInput, n: number, inWidth: number, out: Float32Array): void {
  if (n === 0) {
    out.fill(0, 0, 2 * inWidth)
    return
  }
  fillPool(x, n, inWidth, out)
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
 * accumulate in doubles and each score is stored as float32, as every op does. Reuses `out` when large enough.
 */
export function scoreRows(
  query: ArrayLike<number>,
  table: ArrayLike<number>,
  rows: number,
  size: number,
  out?: Float32Array,
): Float32Array {
  if (query.length < size) throw new RangeError(`expected a query of ${size} values, got ${query.length}`)
  if (table.length < rows * size) throw new RangeError(`expected ${rows * size} table values, got ${table.length}`)
  const scores = out !== undefined && out.length >= rows ? out : new Float32Array(rows)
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

const RADIX_THRESHOLD = 64
const RADIX_11 = 1 << 11
const RADIX_10 = 1 << 10
const radixC0 = new Uint32Array(RADIX_11)
const radixC1 = new Uint32Array(RADIX_11)
const radixC2 = new Uint32Array(RADIX_10)
let radixKeys = new Uint32Array(0)
let radixIdxA = new Uint32Array(0)
let radixIdxB = new Uint32Array(0)

function prefixSums(counts: Uint32Array, total: number): boolean {
  let sum = 0
  for (let i = 0; i < counts.length; i++) {
    const c = counts[i]!
    if (c === total) return true
    counts[i] = sum
    sum += c
  }
  return false
}

/** The first `limit` rows of the ranking, by a stable radix sort of all of them. `undefined` when a score is NaN. */
function rankFloat32Radix(ids: readonly string[], scores: Float32Array, limit: number): RetrieveMatch[] | undefined {
  const n = ids.length
  if (radixKeys.length < n) {
    radixKeys = new Uint32Array(n)
    radixIdxA = new Uint32Array(n)
    radixIdxB = new Uint32Array(n)
  }
  const bits = new Uint32Array(scores.buffer, scores.byteOffset, n)
  const keys = radixKeys
  radixC0.fill(0)
  radixC1.fill(0)
  radixC2.fill(0)
  for (let i = 0; i < n; i++) {
    const b = bits[i]!
    if ((b & 0x7fffffff) > 0x7f800000) return undefined
    // Map IEEE-754 float32 bits to unsigned descending order, normalizing -0 to +0 so ties match JS subtraction.
    const key = (b & 0x80000000) !== 0 ? (b === 0x80000000 ? 0x7fffffff : b) : (b ^ 0x7fffffff) >>> 0
    keys[i] = key
    radixC0[key & 0x7ff] = radixC0[key & 0x7ff]! + 1
    radixC1[(key >>> 11) & 0x7ff] = radixC1[(key >>> 11) & 0x7ff]! + 1
    radixC2[key >>> 22] = radixC2[key >>> 22]! + 1
  }
  let src = radixIdxA
  let dst = radixIdxB
  let initialized = false
  if (!prefixSums(radixC0, n)) {
    for (let i = 0; i < n; i++) {
      const b = keys[i]! & 0x7ff
      const pos = radixC0[b]!
      radixC0[b] = pos + 1
      src[pos] = i
    }
    initialized = true
  }
  if (!prefixSums(radixC1, n)) {
    if (initialized) {
      for (let i = 0; i < n; i++) {
        const idx = src[i]!
        const b = (keys[idx]! >>> 11) & 0x7ff
        const pos = radixC1[b]!
        radixC1[b] = pos + 1
        dst[pos] = idx
      }
      const swap = src
      src = dst
      dst = swap
    } else {
      for (let i = 0; i < n; i++) {
        const b = (keys[i]! >>> 11) & 0x7ff
        const pos = radixC1[b]!
        radixC1[b] = pos + 1
        src[pos] = i
      }
      initialized = true
    }
  }
  if (!prefixSums(radixC2, n)) {
    if (initialized) {
      for (let i = 0; i < n; i++) {
        const idx = src[i]!
        const b = keys[idx]! >>> 22
        const pos = radixC2[b]!
        radixC2[b] = pos + 1
        dst[pos] = idx
      }
      src = dst
    } else {
      for (let i = 0; i < n; i++) {
        const b = keys[i]! >>> 22
        const pos = radixC2[b]!
        radixC2[b] = pos + 1
        src[pos] = i
      }
      initialized = true
    }
  }
  const out: RetrieveMatch[] = []
  // Sized once, so a large table's ranking is not copied each time the array grows. Every entry is written below.
  out.length = limit
  if (initialized) {
    for (let i = 0; i < limit; i++) {
      const idx = src[i]!
      out[i] = { id: ids[idx]!, score: scores[idx]! }
    }
  } else {
    for (let i = 0; i < limit; i++) out[i] = { id: ids[i]!, score: scores[i]! }
  }
  return out
}

/** Every row as `{ id, score }`, the highest score first, table order on a tie. */
export function rankRows(ids: readonly string[], scores: ArrayLike<number>): RetrieveMatch[] {
  const n = ids.length
  if (scores.length !== n) throw new RangeError(`expected ${n} scores, got ${scores.length}`)
  if (n >= RADIX_THRESHOLD && scores instanceof Float32Array) {
    const ranked = rankFloat32Radix(ids, scores, n)
    if (ranked !== undefined) return ranked
  }
  const out: RetrieveMatch[] = []
  for (let i = 0; i < n; i++) out.push({ id: ids[i]!, score: scores[i] ?? 0 })
  // Array.prototype.sort is stable in ES2019+, so rows with equal scores keep table order.
  out.sort((a, b) => b.score - a.score)
  return out
}

/**
 * The first `limit` rows of the ranking, by one pass over the scores. The heap keeps the best rows seen, the worst of
 * them at the root, in arrays of `limit` numbers. `undefined` once more than `replacements` rows entered a full heap,
 * as when the scores rise in table order and nearly every row does.
 */
function topRowsHeap(
  ids: readonly string[],
  scores: Float32Array,
  limit: number,
  replacements: number,
): RetrieveMatch[] | undefined {
  const rows = new Uint32Array(limit)
  const values = new Float32Array(limit)
  /** Puts a row in the heap of `size` at `at`, below every child that ranks lower: a lower score, or a later row. */
  const sink = (at: number, row: number, value: number, size: number): void => {
    let hole = at
    for (;;) {
      let child = hole * 2 + 1
      if (child >= size) break
      let low = values[child]!
      const right = child + 1
      if (right < size) {
        const other = values[right]!
        if (other < low || (other === low && rows[right]! > rows[child]!)) {
          child = right
          low = other
        }
      }
      if (value < low || (value === low && row > rows[child]!)) break
      rows[hole] = rows[child]!
      values[hole] = low
      hole = child
    }
    rows[hole] = row
    values[hole] = value
  }
  for (let i = 0; i < limit; i++) {
    rows[i] = i
    values[i] = scores[i]!
  }
  for (let i = (limit >> 1) - 1; i >= 0; i--) sink(i, rows[i]!, values[i]!, limit)
  let lowest = values[0]!
  let left = replacements
  for (let i = limit; i < scores.length; i++) {
    const score = scores[i]!
    // An equal score ranks below every kept row, since the row comes later in the table.
    if (score > lowest) {
      if (left-- === 0) return undefined
      sink(0, i, score, limit)
      lowest = values[0]!
    }
  }
  // Take the worst row out until none is left: the ranking from its end to its start.
  const order = new Uint32Array(limit)
  for (let size = limit - 1; size >= 0; size--) {
    order[size] = rows[0]!
    sink(0, rows[size]!, values[size]!, size)
  }
  const out: RetrieveMatch[] = []
  for (let i = 0; i < limit; i++) out.push({ id: ids[order[i]!]!, score: scores[order[i]!]! })
  return out
}

// When the heap runs, measured against the full ranking on random, rising, falling and tied scores (Node 24, arm64).
/** It runs when it keeps at most one row in this many, */
const HEAP_SHARE = 64
/** and gives way to the radix sort once one row in this many has replaced a kept one. */
const HEAP_REPLACED = 12

/**
 * The first `limit` rows of `rankRows(ids, scores)`, every row when `limit` is above their count. It makes `limit`
 * objects, except on a table too small for the radix sort. No score may be NaN: `run` returns `RUN_OUTPUT_NONFINITE`
 * before this.
 */
export function topRows(ids: readonly string[], scores: Float32Array, limit: number): RetrieveMatch[] {
  const n = ids.length
  if (limit >= n) return rankRows(ids, scores)
  if (scores.length !== n) throw new RangeError(`expected ${n} scores, got ${scores.length}`)
  let top: RetrieveMatch[] | undefined
  if (limit * HEAP_SHARE <= n) top = topRowsHeap(ids, scores, limit, Math.floor(n / HEAP_REPLACED))
  if (top === undefined && n >= RADIX_THRESHOLD) top = rankFloat32Radix(ids, scores, limit)
  return top ?? rankRows(ids, scores).slice(0, limit)
}

export const retrieveDecode: HeadForwardOp<RetrieveHead>['decode'] = (_head, logits, _n, ids) =>
  rankRows(tableIds(ids), logits)
