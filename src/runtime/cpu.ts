// The CPU backend: the shared forward pass over the featurized rows. Owner: R1.
// SPEC.md section 9: the CPU forward pass is the trainer's forward pass, the same function from src/kit/forward.ts.
// Between two similar runs it recomputes only what the changed tokens reach (SPEC.md section 9, Runs that repeat).

import { forward } from '../kit/forward.ts'
import type { ForwardScratch } from '../kit/forward.ts'
import type { FeatureRows, ModelPlan } from '../types.ts'

/** Multiply-adds of a run (`macsPerToken * tokens`) from which a model keeps it. Below, a run costs too little. */
export const REUSE_MIN_MACS = 50_000
/** The most bytes a model may keep of its previous run. One that needs more, by its `input.max`, keeps nothing. */
export const REUSE_MAX_BYTES = 32 * 1024 * 1024

/** What a model keeps of its latest run at or above `REUSE_MIN_MACS`, with room for `input.max` tokens. */
export interface PreviousRun {
  /** Tokens of the run, 0 before the first one and after one that threw. */
  count: number
  readonly rows: Int32Array
  /** Allocated by the first run that resembles the one before it, so a list of unlike inputs keeps rows only. */
  outputs?: readonly Float32Array[]
}

/** `undefined` when the previous run of this model could take more than `REUSE_MAX_BYTES`. */
export function createPreviousRun({ ops, slots, maxTokens }: ModelPlan): PreviousRun | undefined {
  const width = ops.reduce((sum, op) => sum + op.outWidth, slots)
  return width * maxTokens * 4 > REUSE_MAX_BYTES ? undefined : { count: 0, rows: new Int32Array(maxTokens * slots) }
}

/**
 * Makes this run the previous one. Returns the kept outputs to run through, each value moved to its place in this run,
 * or `undefined` when an ordinary pass is the better one.
 */
function keep(plan: ModelPlan, { rows, count }: FeatureRows, previous: PreviousRun): ForwardScratch | undefined {
  const { macsPerToken, maxTokens, ops, slots } = plan
  if (macsPerToken * count < REUSE_MIN_MACS) return undefined
  // The changed tokens lie between the longest start and the longest end both runs share. That end moved by `moved`.
  const moved = count - previous.count
  const same = (token: number, before: number): boolean => {
    for (let s = 0; s < slots; s++) {
      if (rows[token * slots + s] !== previous.rows[before * slots + s]) return false
    }
    return true
  }
  let from = 0
  let to = count
  while (from < to && from < to - moved && same(from, from)) from++
  while (from < to && from < to - moved && same(to - 1, to - moved - 1)) to--
  previous.outputs?.forEach((output, index) => {
    const width = ops[index]!.outWidth
    output.copyWithin(to * width, (to - moved) * width, previous.count * width)
  })
  if (!previous.outputs && (to - from) * 2 <= count) {
    previous.outputs = ops.map((op) => new Float32Array(maxTokens * op.outWidth))
    from = 0
    to = count
  }
  previous.rows.set(rows.subarray(0, count * slots))
  const { outputs } = previous
  // Until the pass is over the outputs belong to no run, so one that throws leaves no previous run behind.
  previous.count = outputs ? 0 : count
  return outputs && { outputs, changed: { from, to } }
}

/**
 * Raw logits for one featurized input: `count * outWidth` for a tag head, `outWidth` for a pooled or retrieve head.
 * With `scratch` or `previous` the array may be longer and belongs to the model: the next run overwrites it.
 */
export function runCpu(
  plan: ModelPlan,
  weights: Float32Array,
  rows: FeatureRows,
  scratch?: ForwardScratch,
  previous?: PreviousRun,
): Float32Array {
  const kept = previous && keep(plan, rows, previous)
  const out = forward(plan, weights, rows.rows, rows.count, undefined, undefined, kept ?? scratch)
  if (kept) previous.count = rows.count
  return out
}
