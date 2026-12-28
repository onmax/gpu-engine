// The CPU backend: the shared forward pass over the featurized rows. Owner: R1.
// SPEC.md section 9: the CPU forward pass is the trainer's forward pass, the same function from src/kit/forward.ts.
// Between two similar runs it recomputes only what the changed tokens reach (SPEC.md section 9, Runs that repeat).

import { forward } from '../kit/forward.ts'
import type { ForwardScratch } from '../kit/forward.ts'
import type { FeatureRows, ModelPlan, OpPlan } from '../types.ts'

const isPerInput = ({ spec }: OpPlan): boolean => spec.kind === 'pooled' || spec.kind === 'retrieve'

/** Multiply-adds of a run (`macsPerToken * tokens`) from which a model keeps it. Below, a run costs too little. */
export const REUSE_MIN_MACS = 50_000
/** The most bytes a model may keep of its previous run. A run that needs more makes the whole pass and is not kept. */
export const REUSE_MAX_BYTES = 32 * 1024 * 1024

/** Grows a token capacity geometrically to hold `needed` tokens, capped at `max`. */
export function nextCapacity(current: number, needed: number, max: number): number {
  let cap = current > 0 ? current : 16
  while (cap < needed) cap *= 2
  return cap > max ? max : cap
}

/** What a model keeps of its latest run at or above `REUSE_MIN_MACS` that had at most `room` tokens. */
export interface PreviousRun {
  /** Tokens of the run, 0 before the first one and after one that threw. */
  count: number
  /** The most tokens it holds: `input.max`, or fewer where `REUSE_MAX_BYTES` ends first. */
  readonly room: number
  /** Feature rows of the kept run; grows on demand up to `room` tokens. */
  rows: Int32Array
  /** Allocated by the first run that resembles the one before it, so a list of unlike inputs keeps rows only. */
  outputs?: Float32Array[]
}

export function createPreviousRun({ ops, slots, maxTokens, macsPerToken }: ModelPlan): PreviousRun | undefined {
  let perToken = slots
  let fixed = 0
  for (const op of ops) {
    if (isPerInput(op)) fixed += op.outWidth
    else perToken += op.outWidth
  }
  const budget = REUSE_MAX_BYTES - fixed * 4
  if (budget <= 0) return undefined
  const room = Math.min(maxTokens, Math.floor(budget / (perToken * 4)))
  if (room < 1 || macsPerToken * room < REUSE_MIN_MACS) return undefined
  return { count: 0, room, rows: new Int32Array(0) }
}

/**
 * Makes this run the previous one. Returns the kept outputs to run through, each value moved to its place in this run,
 * or `undefined` when an ordinary pass is the better one.
 */
function keep(plan: ModelPlan, { rows, count }: FeatureRows, previous: PreviousRun): ForwardScratch | undefined {
  const { ops, slots } = plan
  const prevCount = previous.count
  const prevRows = previous.rows
  // The changed tokens lie between the longest start and the longest end both runs share. That end moved by `moved`.
  let moved = count - prevCount
  let start = 0
  while (start < Math.min(count, prevCount) * slots && rows[start] === prevRows[start]) start++
  let from = Math.floor(start / slots)
  function suffix(shift: number): number {
    let end = count * slots
    const offset = shift * slots
    while (end > from * slots + Math.max(0, offset) && rows[end - 1] === prevRows[end - 1 - offset]) end--
    return Math.ceil(end / slots)
  }
  let to = suffix(moved)
  // An insertion in a full window drops the last token. Only pointwise layers can ignore that lost neighbour.
  if (
    moved === 0 &&
    to === count &&
    from < count &&
    !ops.some(({ spec }) => spec.kind === 'conv' || spec.kind === 'biScan')
  ) {
    moved = 1
    to = suffix(moved)
  }
  const existing = previous.outputs
  if (existing !== undefined) {
    for (let index = 0; index < existing.length; index++) {
      const op = ops[index]!
      if (isPerInput(op)) continue
      const width = op.outWidth
      const output = existing[index]!
      if (output.length < count * width) {
        const next = new Float32Array(nextCapacity(output.length / width, count, previous.room) * width)
        if (from > 0) next.set(output.subarray(0, from * width), 0)
        if (to < count) next.set(output.subarray((to - moved) * width, prevCount * width), to * width)
        existing[index] = next
      } else if (moved !== 0 && to < count) {
        output.copyWithin(to * width, (to - moved) * width, (count - moved) * width)
      }
    }
  } else if ((to - from) * 2 <= count) {
    const cap = nextCapacity(0, count, previous.room)
    previous.outputs = ops.map((op) => new Float32Array(isPerInput(op) ? op.outWidth : cap * op.outWidth))
    from = 0
    to = count
  }
  const neededRows = count * slots
  if (previous.rows.length < neededRows) {
    previous.rows = new Int32Array(nextCapacity(previous.rows.length / slots, count, previous.room) * slots)
  }
  previous.rows.set(rows.subarray(0, neededRows))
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
