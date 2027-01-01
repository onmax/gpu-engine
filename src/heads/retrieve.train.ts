// `retrieve` head: initialisation, backward pass, the score step's backward pass, negatives, gold encoding and loss.
// Owner: RH1.
//
// The head's op trains as the `pooled` pool and linear step. The score step's backward pass sends the gradient of every
// score to both sides of the one tower:
//   dQuery[i] = sum over r of dScore[r] * table[r, i]      dTable[r, i] = dScore[r] * query[i]
// The loss is softmax cross-entropy over the scores of an example's candidates with every gold row counted as right:
//   loss = log sum over candidates of exp(score) - log sum over gold of exp(score)

import type { HeadTrainOp } from '../kit/ops.ts'
import type { Random, RetrieveHead } from '../types.ts'
import { poolLinearBackward, poolLinearInit } from './pooled.train.ts'
import { tableIds } from './retrieve.cpu.ts'
import { goldRows } from './retrieve.gold.ts'

/** The score step, backward: the gradient of the query [size] and of every row vector [rows, size]. */
export function scoreBackward(
  query: ArrayLike<number>,
  table: ArrayLike<number>,
  rows: number,
  size: number,
  dScores: ArrayLike<number>,
): { readonly dQuery: Float32Array; readonly dTable: Float32Array } {
  const dQuery = new Float32Array(size)
  const dTable = new Float32Array(rows * size)
  for (let i = 0; i < size; i++) {
    let sum = 0
    for (let r = 0; r < rows; r++) sum += (dScores[r] ?? 0) * (table[r * size + i] ?? 0)
    dQuery[i] = sum
  }
  for (let r = 0; r < rows; r++) {
    const d = dScores[r] ?? 0
    for (let i = 0; i < size; i++) dTable[r * size + i] = d * (query[i] ?? 0)
  }
  return { dQuery, dTable }
}

/** Above this many table rows per negative, drawing without listing the other rows is the faster way. */
const LISTED_ROWS_PER_NEGATIVE = 16

/**
 * An example's candidate rows: its gold rows first, in gold order, then `negatives` other rows drawn without
 * replacement from `random` (every other row when the table has no more).
 */
export function sampleCandidates(gold: ArrayLike<number>, rows: number, negatives: number, random: Random): number[] {
  const right = Array.from(gold)
  const draw = rows > LISTED_ROWS_PER_NEGATIVE * negatives ? drawUnlisted : drawListed
  return [...right, ...draw(right, rows, negatives, random)]
}

/** The first `negatives` places of a Fisher-Yates shuffle over the list of every row that is not in `right`. */
function drawListed(right: readonly number[], rows: number, negatives: number, random: Random): number[] {
  const others: number[] = []
  const excluded = right.length > 32 ? new Set(right) : undefined
  for (let r = 0; r < rows; r++) if (!(excluded ? excluded.has(r) : right.includes(r))) others.push(r)
  const take = Math.min(negatives, others.length)
  for (let j = 0; j < take; j++) {
    const k = j + Math.floor(random() * (others.length - j))
    const value = others[k] ?? 0
    others[k] = others[j] ?? 0
    others[j] = value
  }
  return others.slice(0, take)
}

/**
 * The same draws and the same rows as `drawListed`, in time that does not grow with the table: it keeps only the
 * places of the list that a swap changed and computes the others.
 */
function drawUnlisted(right: readonly number[], rows: number, negatives: number, random: Random): number[] {
  const skipped = [...new Set(right)].filter((row) => row >= 0 && row < rows).toSorted((a, b) => a - b)
  const swapped = new Map<number, number>()
  const at = (place: number): number => {
    const moved = swapped.get(place)
    if (moved !== undefined) return moved
    if (skipped.length === 1) return place < skipped[0]! ? place : place + 1
    // Before skipped[i] there are skipped[i] - i eligible rows. Count the exclusions before this place.
    let low = 0
    let high = skipped.length
    while (low < high) {
      const mid = Math.floor((low + high) / 2)
      if (skipped[mid]! - mid <= place) low = mid + 1
      else high = mid
    }
    return place + low
  }
  const count = rows - skipped.length
  const take = Math.min(negatives, count)
  const drawn: number[] = []
  for (let j = 0; j < take; j++) {
    const k = j + Math.floor(random() * (count - j))
    drawn.push(at(k))
    // Place `j` is never read again, so only `k` needs its new row.
    swapped.set(k, at(j))
  }
  return drawn
}

/**
 * `log sum of exp(values[k])` over the picked `k`, as the picked max and the log of the sum shifted by it. The two
 * stay apart because adding a large max to the log of the sum rounds the log away.
 */
function logSumExp(values: ArrayLike<number>, pick: (index: number) => boolean): { max: number; log: number } {
  let max = Number.NEGATIVE_INFINITY
  for (let k = 0; k < values.length; k++) if (pick(k)) max = Math.max(max, values[k] ?? 0)
  let sum = 0
  for (let k = 0; k < values.length; k++) if (pick(k)) sum += Math.exp((values[k] ?? 0) - max)
  return { max, log: Math.log(sum) }
}

/**
 * Loss-only softmax cross-entropy over `length` candidate scores for `meanLoss`: skips `dLogits`, `Set` allocation
 * and the second `Math.exp` pass while preserving exact ascending-index summation order.
 */
export function retrieveLossOnly(scores: Float32Array, length: number, gold: ArrayLike<number>): number {
  const goldCount = gold.length
  if (goldCount < 1) throw new RangeError('expected at least one gold candidate')
  let allMax = Number.NEGATIVE_INFINITY
  for (let k = 0; k < length; k++) allMax = Math.max(allMax, scores[k]!)
  let allSum = 0
  for (let k = 0; k < length; k++) allSum += Math.exp(scores[k]! - allMax)
  const allLog = Math.log(allSum)

  if (goldCount === 1) {
    const g = gold[0]!
    if (g >= 0 && g < length) {
      const goldMax = scores[g]!
      const goldLog = Number.isFinite(goldMax) ? 0 : Math.log(Math.exp(goldMax - goldMax))
      return allMax - goldMax + (allLog - goldLog)
    }
    return allMax - Number.NEGATIVE_INFINITY + (allLog - Number.NEGATIVE_INFINITY)
  }

  let goldMax = Number.NEGATIVE_INFINITY
  let goldSum = 0
  if (goldCount === 2) {
    const g0 = gold[0]!
    const g1 = gold[1]!
    const ok0 = g0 >= 0 && g0 < length
    const ok1 = g1 >= 0 && g1 < length && g1 !== g0
    if (ok0) goldMax = Math.max(goldMax, scores[g0]!)
    if (ok1) goldMax = Math.max(goldMax, scores[g1]!)
    if (ok0) goldSum += Math.exp(scores[g0]! - goldMax)
    if (ok1) goldSum += Math.exp(scores[g1]! - goldMax)
  } else {
    const sorted: number[] = []
    for (let i = 0; i < goldCount; i++) {
      const g = gold[i]!
      if (g >= 0 && g < length) sorted.push(g)
    }
    sorted.sort((a, b) => a - b)
    let prev = -1
    for (let i = 0; i < sorted.length; i++) {
      const g = sorted[i]!
      if (g === prev) continue
      prev = g
      goldMax = Math.max(goldMax, scores[g]!)
    }
    prev = -1
    for (let i = 0; i < sorted.length; i++) {
      const g = sorted[i]!
      if (g === prev) continue
      prev = g
      goldSum += Math.exp(scores[g]! - goldMax)
    }
  }
  return allMax - goldMax + (allLog - Math.log(goldSum))
}

export const retrieveTrain: HeadTrainOp<RetrieveHead> = {
  init: poolLinearInit,
  backward: poolLinearBackward,

  // Gold ids as row indices into the table's ids.
  encodeGold(_head, gold, _tokens, ids) {
    return Int32Array.from(goldRows(gold, tableIds(ids)))
  },

  // `logits` are the candidates' scores and `gold` the positions of the right candidates among them.
  loss(_head, logits, gold) {
    if (gold.length < 1) throw new RangeError('expected at least one gold candidate')
    const right = new Set(Array.from(gold))
    const all = logSumExp(logits, () => true)
    const golds = logSumExp(logits, (k) => right.has(k))
    const dLogits = new Float32Array(logits.length)
    for (let k = 0; k < logits.length; k++) {
      const value = logits[k] ?? 0
      dLogits[k] = Math.exp(value - all.max - all.log) - (right.has(k) ? Math.exp(value - golds.max - golds.log) : 0)
    }
    return { loss: all.max - golds.max + (all.log - golds.log), dLogits }
  },
}
