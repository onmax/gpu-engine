// The CPU backend: the shared forward pass over the featurized rows. Owner: R1.
// SPEC.md section 9: the CPU forward pass is the trainer's forward pass, the same function from src/kit/forward.ts.
// Between two similar runs it recomputes only what the changed tokens reach (SPEC.md section 9, Runs that repeat).

import { forward } from '../kit/forward.ts'
import type { ForwardScratch } from '../kit/forward.ts'
import type { TokenSpan } from '../kit/ops.ts'
import { isPerInput } from '../kit/plan.ts'
import type { FeatureRows, ModelPlan } from '../types.ts'

/** Multiply-adds of a run (`macsPerToken * tokens`) from which a model keeps it. Below, a run costs too little. */
export const REUSE_MIN_MACS = 50_000
/** The most bytes a model keeps of its previous run. A longer run is not kept. */
export const REUSE_MAX_BYTES = 32 * 1024 * 1024

/** What a model keeps of its latest run at or above `REUSE_MIN_MACS`: its feature rows and the output of every op. */
export interface PreviousRun {
  /** Tokens of the run, 0 before the first one and after one that threw. */
  count: number
  rows: Int32Array
  /** Allocated by the first run that resembles the one before it, so a list of unlike inputs keeps rows only. */
  outputs: readonly Float32Array[] | undefined
}

export const createPreviousRun = (): PreviousRun => ({ count: 0, rows: new Int32Array(0), outputs: undefined })

/** Bytes a previous run of up to `tokens` tokens takes. */
const keptBytes = ({ ops, slots }: ModelPlan, tokens: number): number =>
  4 * ops.reduce((sum, op) => sum + (isPerInput(op) ? 1 : tokens) * op.outWidth, tokens * slots)

/** The tokens of `next` between the longest start and the longest end it shares with the previous run. */
function changedTokens(previous: PreviousRun, next: Int32Array, count: number, slots: number): TokenSpan {
  const { rows, count: before } = previous
  const shorter = Math.min(count, before)
  let from = 0
  const limit = shorter * slots
  while (from < limit && next[from] === rows[from]) from++
  from = Math.floor(from / slots)
  let same = 0
  const left = (shorter - from) * slots
  const nextEnd = count * slots - 1
  const end = before * slots - 1
  while (same < left && next[nextEnd - same] === rows[end - same]) same++
  return { from, to: count - Math.floor(same / slots) }
}

/** `forward` through the outputs of the previous run, or `undefined` when an ordinary pass is the better one. */
function runKept(
  plan: ModelPlan,
  weights: Float32Array,
  { rows, count }: FeatureRows,
  previous: PreviousRun,
): Float32Array | undefined {
  const { ops, slots, maxTokens } = plan
  if (plan.macsPerToken * count < REUSE_MIN_MACS) return undefined
  if (previous.rows.length < count * slots) {
    // Room for the next power of two, so a text that grows starts over only when it doubles.
    const tokens = Math.min(maxTokens, 2 ** Math.ceil(Math.log2(count)))
    if (keptBytes(plan, tokens) > REUSE_MAX_BYTES) return undefined
    const grown = new Int32Array(tokens * slots)
    grown.set(previous.rows.subarray(0, previous.count * slots))
    previous.rows = grown
    previous.outputs = undefined
  }
  const before = previous.count
  let changed = changedTokens(previous, rows, count, slots)
  // A run that throws leaves no previous run behind.
  previous.count = 0
  previous.rows.set(rows.subarray(0, count * slots))
  let { outputs } = previous
  if (outputs === undefined) {
    if (before === 0 || (changed.to - changed.from) * 2 > count) {
      previous.count = count
      return undefined
    }
    const tokens = previous.rows.length / slots
    outputs = ops.map((op) => new Float32Array(isPerInput(op) ? op.outWidth : tokens * op.outWidth))
    previous.outputs = outputs
    changed = { from: 0, to: count }
  } else if (count === before && changed.from === count) {
    previous.count = count
    return outputs.at(-1)
  } else if (count !== before) {
    for (const [index, op] of ops.entries()) {
      if (isPerInput(op)) continue
      const { outWidth } = op
      outputs[index]?.copyWithin(changed.to * outWidth, (changed.to + before - count) * outWidth, before * outWidth)
    }
  }
  const out = forward(plan, weights, rows, count, undefined, undefined, undefined, { outputs, changed })
  previous.count = count
  return out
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
  const kept = previous === undefined ? undefined : runKept(plan, weights, rows, previous)
  return kept ?? forward(plan, weights, rows.rows, rows.count, undefined, undefined, scratch)
}
