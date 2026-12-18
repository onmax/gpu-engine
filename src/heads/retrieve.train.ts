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
import { goldRows, tableIds } from './retrieve.ts'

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

/**
 * An example's candidate rows: its gold rows first, in gold order, then `negatives` other rows drawn without
 * replacement from `random` (every other row when the table has no more).
 */
export function sampleCandidates(gold: ArrayLike<number>, rows: number, negatives: number, random: Random): number[] {
  const right = Array.from(gold)
  const others: number[] = []
  for (let r = 0; r < rows; r++) if (!right.includes(r)) others.push(r)
  const take = Math.min(negatives, others.length)
  for (let j = 0; j < take; j++) {
    const k = j + Math.floor(random() * (others.length - j))
    const value = others[k] ?? 0
    others[k] = others[j] ?? 0
    others[j] = value
  }
  return [...right, ...others.slice(0, take)]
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
