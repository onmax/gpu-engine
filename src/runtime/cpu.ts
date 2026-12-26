// The CPU backend: the shared forward pass over the featurized rows. Owner: R1.
// SPEC.md section 9: the CPU forward pass is the trainer's forward pass, the same function from src/kit/forward.ts.
// Between two similar runs it recomputes only what the changed tokens reach (SPEC.md section 9, Runs that repeat).

import { forward } from '../kit/forward.ts'
import type { ForwardScratch } from '../kit/forward.ts'
import type { FeatureRows, ModelPlan } from '../types.ts'

/** Multiply-adds of a run (`macsPerToken * tokens`) from which a model keeps it. Below, a run costs too little. */
export const REUSE_MIN_MACS = 50_000
/** The most bytes a model may keep of its previous run. A run that needs more makes the whole pass and is not kept. */
export const REUSE_MAX_BYTES = 32 * 1024 * 1024

/** What a model keeps of its latest run at or above `REUSE_MIN_MACS` that had at most `room` tokens. */
export interface PreviousRun {
  /** Tokens of the run, 0 before the first one and after one that threw. */
  count: number
  /** The most tokens it holds: `input.max`, or fewer where `REUSE_MAX_BYTES` ends first. */
  readonly room: number
  readonly rows: Int32Array
  /** Allocated by the first run that resembles the one before it, so a list of unlike inputs keeps rows only. */
  outputs?: readonly Float32Array[]
}

export function createPreviousRun({ ops, slots, maxTokens }: ModelPlan): PreviousRun {
  const width = ops.reduce((sum, op) => sum + op.outWidth, slots)
  const room = Math.min(maxTokens, Math.floor(REUSE_MAX_BYTES / (width * 4)))
  return { count: 0, room, rows: new Int32Array(room * slots) }
}

/**
 * Makes this run the previous one. Returns the kept outputs to run through, each value moved to its place in this run,
 * or `undefined` when an ordinary pass is the better one.
 */
function keep(plan: ModelPlan, { rows, count }: FeatureRows, previous: PreviousRun): ForwardScratch | undefined {
  const { ops, slots } = plan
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
    previous.outputs = ops.map((op) => new Float32Array(previous.room * op.outWidth))
    from = 0
    to = count
  }
  previous.rows.set(rows.subarray(0, count * slots))
  // Until the pass is over there is no previous run, so one that throws leaves none behind.
  previous.count = 0
  const { outputs } = previous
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
  const { count } = rows
  const replaced =
    previous && count <= previous.room && plan.macsPerToken * count >= REUSE_MIN_MACS ? previous : undefined
  const kept = replaced && keep(plan, rows, replaced)
  const out = forward(plan, weights, rows.rows, count, undefined, undefined, kept ?? scratch)
  if (replaced) replaced.count = count
  return out
}
