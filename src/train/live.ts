// The weights a training run can move (SPEC.md section 5, Trainer, Unreached embedding rows).
//
// `embed` starts its table at zero (src/layers/embed.train.ts) and its backward pass writes only the rows its tokens
// name, so a table row that no training input reaches keeps a zero weight, gradient and moments at every step. Adam
// leaves a zero weight with a zero gradient and zero moments alone. None of this is taken on trust: `liveRanges` reads
// the initial weights, so a row that starts elsewhere is live, and `checkSkipped` throws once a skipped weight or its
// gradient is not zero.

import type { ModelPlan } from '../types.ts'

/** The feature rows of one training input: a train example or a retrieve head's table row. */
interface Reached {
  readonly rows: Int32Array
  readonly n: number
}

/**
 * Every weight except the `embed` table rows that none of `inputs` reaches and that are zero in `weights`, a seed's
 * initial weights. As ascending `from, end` pairs: the range `k` covers the weights from `ranges[2 * k]` up to, not
 * including, `ranges[2 * k + 1]`. Plain numbers, since a large table has offsets past the 2^31 an `Int32Array` holds.
 */
export function liveRanges(
  modelPlan: ModelPlan,
  inputs: Iterable<Reached>,
  weights: ArrayLike<number>,
): readonly number[] {
  const [embed] = modelPlan.ops
  const table = embed?.tensors[0]
  if (embed?.spec.kind !== 'embed' || table === undefined) return [0, modelPlan.size]
  const { inWidth: slots, outWidth: size } = embed
  const live = new Uint8Array(modelPlan.rows)
  for (const { rows, n } of inputs) {
    for (let at = 0; at < n * slots; at++) {
      const row = rows[at]!
      // -1 is an empty slot.
      if (row >= 0) live[row] = 1
    }
  }
  for (let row = 0; row < live.length; row++) {
    const end = table.offset + (row + 1) * size
    for (let at = end - size; live[row] === 0 && at < end; at++) if (weights[at] !== 0) live[row] = 1
  }
  const ranges: number[] = []
  // The table comes first in the plan; the last range runs on through every weight after it.
  let from = -1
  for (let row = 0; row < live.length; row++) {
    if (live[row] === 1 && from < 0) from = table.offset + row * size
    if (live[row] === 0 && from >= 0) {
      ranges.push(from, table.offset + row * size)
      from = -1
    }
  }
  ranges.push(from < 0 ? table.offset + table.length : from, modelPlan.size)
  return ranges
}

/**
 * Throws when a weight outside `ranges` in one of `weights`, the float and the quantized ones, or its gradient, is not
 * zero. The trainer never resets or steps those, so one check before a checkpoint finds every write since the seed
 * started.
 */
export function checkSkipped(ranges: readonly number[], weights: readonly Float32Array[], grads: Float32Array): void {
  let from = 0
  for (let k = 0; k < ranges.length; k += 2) {
    const end = ranges[k]!
    for (const values of [...weights, grads]) {
      for (let index = from; index < end; index++) {
        if (values[index] !== 0) {
          throw new Error(
            `the trainer skipped weight ${index} as unreached, but its ${values === grads ? 'gradient' : 'value'} is ${values[index]}`,
          )
        }
      }
    }
    from = ranges[k + 1]!
  }
}
