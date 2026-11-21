// `retrieve` head: forward pass, WGSL template, the score step and decode. Owner: RH1.
//
// One shared tower: the `net`, then the head's op, which is the `pooled` pool and linear step with `out = size`
// (`poolLinear`), so the input and every table row become a vector of `size` floats through the same weights.
// The score step is an op of its own, with no tensors, run after the tower against the table's row vectors:
//   score[r] = sum over i of query[i] * table[r * size + i]
// Decode ranks the rows by score, highest first, table order on a tie.

import { engineError } from '../runtime-errors.ts'
import type { HeadForwardOp, WgslPass } from '../kit/ops.ts'
import type { Gold, RetrieveHead, RetrieveMatch } from '../types.ts'
import { poolLinear, poolLinearWgsl } from './pooled.ts'

const WORKGROUP = 64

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

/**
 * The score step on WGSL: one pass, one invocation per table row. It reads the query from the tower's output (binding
 * 2) and the row vectors from the weights buffer (binding 0), where they start at `tableOffset`, after the model's
 * parameters, and writes `rows` scores.
 */
export function scoreWgsl(size: number, rows: number, tableOffset: number): readonly WgslPass[] {
  return [
    {
      label: 'retrieve score',
      code: /* wgsl */ `
const SIZE: u32 = ${size}u;
const ROWS: u32 = ${rows}u;
const TABLE: u32 = ${tableOffset}u;

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let r = id.x;
  if (r >= ROWS) {
    return;
  }
  var sum = 0.0;
  for (var i = 0u; i < SIZE; i++) {
    sum += input[i] * weights[TABLE + r * SIZE + i];
  }
  output[r] = sum;
}
`,
      dispatch: () => [Math.ceil(rows / WORKGROUP), 1, 1],
    },
  ]
}

/** Every row as `{ id, score }`, the highest score first, table order on a tie. */
export function rankRows(ids: readonly string[], scores: ArrayLike<number>): RetrieveMatch[] {
  if (scores.length !== ids.length) throw new RangeError(`expected ${ids.length} scores, got ${scores.length}`)
  return ids
    .map((id, index) => ({ id, score: scores[index] ?? 0, index }))
    .toSorted((a, b) => b.score - a.score || a.index - b.index)
    .map(({ id, score }) => ({ id, score }))
}

/**
 * The positions of a retrieve gold in `ids`: an array of at least one id, no repeats, else `DATA_ROW_INVALID`; an id
 * that names no row is `DATA_LABEL_UNKNOWN`. Messages give counts, never ids.
 */
export function goldRows(gold: Gold, ids: readonly string[]): number[] {
  if (typeof gold === 'string' || gold.length === 0) {
    throw engineError('DATA_ROW_INVALID', 'a retrieve head needs `gold` as an array of at least one table row id')
  }
  const values: readonly unknown[] = gold
  const positions: number[] = []
  for (const [index, id] of values.entries()) {
    if (typeof id !== 'string') throw engineError('DATA_ROW_INVALID', `gold[${index}] is not a table row id`)
    const position = ids.indexOf(id)
    if (position < 0) {
      throw engineError('DATA_LABEL_UNKNOWN', `gold[${index}] names none of the ${ids.length} table rows`)
    }
    if (positions.includes(position)) throw engineError('DATA_ROW_INVALID', `gold[${index}] repeats an earlier id`)
    positions.push(position)
  }
  return positions
}

/**
 * Gold in the shape of the head's output, the ranking a perfect model gives: the gold rows in gold order with score 1,
 * then every other row in table order with score 0. Scores compare it with the model's ranking (SPEC.md section 6).
 */
export function goldRanking(gold: Gold, ids: readonly string[]): RetrieveMatch[] {
  const positions = goldRows(gold, tableIds(ids))
  const right = positions.map((position) => ({ id: ids[position] ?? '', score: 1 }))
  const rest: RetrieveMatch[] = []
  for (const [index, id] of ids.entries()) if (!positions.includes(index)) rest.push({ id, score: 0 })
  return [...right, ...rest]
}

export const retrieve: HeadForwardOp<RetrieveHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,

  // `logits` are the scores of the table rows, one per id.
  decode(_head, logits, _n, ids) {
    return rankRows(tableIds(ids), logits)
  },
}
