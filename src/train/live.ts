// The weights a training run can move (SPEC.md section 5, Trainer, Unreached embedding rows).
//
// `embed` starts its table at zero (src/layers/embed.train.ts) and its backward pass writes only the rows its tokens
// name, so a table row that no training input reaches keeps a zero weight, gradient and moments at every step. Adam
// has no weight decay and the trainer clips no gradient norm, so nothing else touches the row either.

import type { ModelPlan } from '../types.ts'

/** The feature rows of one training input: a train example or a retrieve head's table row. */
interface Reached {
  readonly rows: Int32Array
  readonly n: number
}

/**
 * Every weight except the `embed` table rows that none of `inputs` reaches, as ascending `from, end` pairs: the range
 * `k` covers the weights from `ranges[2 * k]` up to, not including, `ranges[2 * k + 1]`. Plain numbers, since a large
 * table has offsets past the 2^31 an `Int32Array` holds.
 */
export function liveRanges(modelPlan: ModelPlan, inputs: Iterable<Reached>): readonly number[] {
  const [embed] = modelPlan.ops
  const table = embed?.tensors[0]
  if (embed?.spec.kind !== 'embed' || table === undefined) return [0, modelPlan.size]
  const { inWidth: slots, outWidth: size } = embed
  const reached = new Uint8Array(modelPlan.rows)
  for (const { rows, n } of inputs) {
    for (let at = 0; at < n * slots; at++) {
      const row = rows[at]!
      // -1 is an empty slot.
      if (row >= 0) reached[row] = 1
    }
  }
  const ranges: number[] = []
  // The table comes first in the plan; the last range runs on through every weight after it.
  let from = -1
  for (let row = 0; row < reached.length; row++) {
    if (reached[row] === 1 && from < 0) from = table.offset + row * size
    if (reached[row] === 0 && from >= 0) {
      ranges.push(from, table.offset + row * size)
      from = -1
    }
  }
  ranges.push(from < 0 ? table.offset + table.length : from, modelPlan.size)
  return ranges
}
