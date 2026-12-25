// `retrieve` head: forward pass, WGSL template, the score step and decode. Owner: RH1.
//
// One shared tower: the `net`, then the head's op, which is the `pooled` pool and linear step with `out = size`
// (`poolLinear`), so the input and every table row become a vector of `size` floats through the same weights.
// The score step is an op of its own, with no tensors, run after the tower against the table's row vectors:
//   score[r] = sum over i of query[i] * table[r * size + i]
// Decode ranks the rows by score, highest first, table order on a tie.

import { evalError } from '../runtime-errors.ts'
import { BATCH_PARAMS } from '../kit/batch.ts'
import type { HeadForwardOp, WgslPass } from '../kit/ops.ts'
import type { Gold, RetrieveHead, RetrieveMatch } from '../types.ts'
import { poolLinear, rankRows, retrieveDecode, scoreRows, tableIds } from './cpu.ts'
import { poolLinearWgsl } from './pooled.ts'

export { rankRows, retrieveDecode, scoreRows, tableIds }

const WORKGROUP = 64

/**
 * The score step on WGSL: one pass, one invocation per table row. It reads the query from the tower's output (binding
 * 2) and the row vectors from the weights buffer (binding 0), where they start at `tableOffset`, after the model's
 * parameters, and writes `rows` scores.
 */
export function scoreWgsl(size: number, rows: number, tableOffset: number): readonly WgslPass[] {
  const module = (batch: boolean) => /* wgsl */ `
const SIZE: u32 = ${size}u;
const ROWS: u32 = ${rows}u;
const TABLE: u32 = ${tableOffset}u;

@group(0) @binding(0) var<storage, read> weights: array<f32>;
${batch ? `${BATCH_PARAMS}\n@group(0) @binding(1) var<uniform> params: Params;\n` : ''}@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let r = ${batch ? 'id.x % ROWS' : 'id.x'};
  if (${batch ? 'id.x >= params.count * ROWS' : 'r >= ROWS'}) {
    return;
  }
  var sum = 0.0;
  for (var i = 0u; i < SIZE; i++) {
    sum += input[${batch ? 'id.x / ROWS * SIZE + i' : 'i'}] * weights[TABLE + r * SIZE + i];
  }
  output[${batch ? 'id.x' : 'r'}] = sum;
}
`
  return [
    {
      label: 'retrieve score',
      code: module(false),
      dispatch: () => [Math.ceil(rows / WORKGROUP), 1, 1],
      batch: {
        code: module(true),
        dispatch: (_n, count) => [Math.ceil((count * rows) / WORKGROUP), 1, 1],
      },
    },
  ]
}

/**
 * The positions of a retrieve gold in `ids`: an array of at least one id, no repeats, else `DATA_ROW_INVALID`; an id
 * that names no row is `DATA_LABEL_UNKNOWN`. Messages give counts, never ids.
 */
export function goldRows(gold: Gold, ids: readonly string[]): number[] {
  if (typeof gold === 'string' || gold.length === 0) {
    throw evalError('DATA_ROW_INVALID', 'a retrieve head needs `gold` as an array of at least one table row id')
  }
  const values: readonly unknown[] = gold
  const positions: number[] = []
  for (const [index, id] of values.entries()) {
    if (typeof id !== 'string') throw evalError('DATA_ROW_INVALID', `gold[${index}] is not a table row id`)
    const position = ids.indexOf(id)
    if (position < 0) {
      throw evalError('DATA_LABEL_UNKNOWN', `gold[${index}] names none of the ${ids.length} table rows`)
    }
    if (positions.includes(position)) throw evalError('DATA_ROW_INVALID', `gold[${index}] repeats an earlier id`)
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
  const ranking = positions.map((position) => ({ id: ids[position] ?? '', score: 1 }))
  const isGold = new Uint8Array(ids.length)
  for (const position of positions) isGold[position] = 1
  for (const [index, id] of ids.entries()) if (isGold[index] === 0) ranking.push({ id, score: 0 })
  return ranking
}

export const retrieve: HeadForwardOp<RetrieveHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,
  // `logits` are the scores of the table rows, one per id.
  decode: retrieveDecode,
}
