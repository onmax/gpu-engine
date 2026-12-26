// int6 quantization: one symmetric scale per tensor, levels -31..31. Owner: K2.
// QAT (straight-through) and `toWeightsFile` both go through these functions, so the quantized weights the trainer
// scores are bitwise the weights the runtime decodes.

import { MAX_INT6_SCALE } from './weights-read.ts'
import type { ModelPlan } from '../types.ts'

export { MAX_INT6_SCALE }

/** The largest int6 level. Levels run from `-INT6_LEVELS` to `INT6_LEVELS`. */
export const INT6_LEVELS = 31

/** Below this magnitude, `largest / 31` can underflow to a float32 subnormal whose rounding can push `|value / scale|` past 31. */
const NORMAL_SCALE_FLOOR = 1e-36

function firstNonFinite(values: Float32Array, from: number, end: number): never {
  for (let i = from; i < end; i++) {
    const value = values[i]!
    if (!Number.isFinite(value)) throw new RangeError(`weight ${i} is ${value}, not a finite number`)
  }
  throw new RangeError(`non-finite weight in [${from}, ${end})`)
}

/** The largest magnitude of `values` from `from` up to, not including, `end`. Throws for a value that is not finite. */
function largestMagnitude(values: Float32Array, from: number, end: number): number {
  const inf = Number.POSITIVE_INFINITY
  let m0 = 0
  let m1 = 0
  let m2 = 0
  let m3 = 0
  const limit = end - 3
  let index = from
  for (; index < limit; index += 4) {
    const a0 = Math.abs(values[index]!)
    const a1 = Math.abs(values[index + 1]!)
    const a2 = Math.abs(values[index + 2]!)
    const a3 = Math.abs(values[index + 3]!)
    if (!(a0 <= m0)) {
      if (!(a0 < inf)) firstNonFinite(values, from, end)
      m0 = a0
    }
    if (!(a1 <= m1)) {
      if (!(a1 < inf)) firstNonFinite(values, from, end)
      m1 = a1
    }
    if (!(a2 <= m2)) {
      if (!(a2 < inf)) firstNonFinite(values, from, end)
      m2 = a2
    }
    if (!(a3 <= m3)) {
      if (!(a3 < inf)) firstNonFinite(values, from, end)
      m3 = a3
    }
  }
  let largest = Math.max(m0, m1, m2, m3)
  for (; index < end; index++) {
    const abs = Math.abs(values[index]!)
    if (!(abs <= largest)) {
      if (!(abs < inf)) firstNonFinite(values, from, end)
      largest = abs
    }
  }
  return largest
}

function scaleOf(largest: number): number {
  return Math.min(Math.fround(largest / INT6_LEVELS), MAX_INT6_SCALE)
}

/** The scale of one tensor: its largest magnitude over 31, rounded to float32, at most `MAX_INT6_SCALE`. */
export function int6Scale(values: Float32Array, offset: number, length: number): number {
  return scaleOf(largestMagnitude(values, offset, offset + length))
}

/**
 * The int6 level of `value`: `round(value / scale)` clamped to -31..31, 0 when the scale is 0. Never -0, so the
 * weights QAT scores and the weights a file decodes to are bitwise equal.
 */
export function int6Level(value: number, scale: number): number {
  if (scale === 0) return 0
  const level = Math.max(-INT6_LEVELS, Math.min(INT6_LEVELS, Math.round(value / scale)))
  return level === 0 ? 0 : level
}

/**
 * Quantizes and dequantizes `source` into `target` at one scale, from `from` up to, not including, `end`.
 * For float32 inputs with a positive float32 scale, `value / scale` is at least 2^-25 away from any non-exact
 * half-integer, so `Math.floor(value / scale + 0.5)` matches `Math.round(value / scale)` bitwise while never
 * producing -0. When `clamp` is false (`largest >= 1e-36`), `scale` is normal and every rounded level lies in [-31, 31].
 */
function quantizeRange(
  source: Float32Array,
  target: Float32Array,
  from: number,
  end: number,
  scale: number,
  clamp: boolean,
): void {
  if (scale === 0) {
    target.fill(0, from, end)
    return
  }
  if (!clamp) {
    for (let index = from; index < end; index++) {
      target[index] = Math.floor(source[index]! / scale + 0.5) * scale
    }
    return
  }
  for (let index = from; index < end; index++) {
    const rounded = Math.floor(source[index]! / scale + 0.5)
    const level = rounded < -INT6_LEVELS ? -INT6_LEVELS : rounded > INT6_LEVELS ? INT6_LEVELS : rounded
    target[index] = level * scale
  }
}

/**
 * Writes the quantized-then-dequantized `source` into `target`, tensor by tensor. `source` may be `target`.
 * `ranges` limits the work to those weights (ascending `from, end` pairs, see src/train/live.ts); every weight outside
 * them must be zero in both arrays, so the result is the same as without it.
 */
export function quantizeInto(
  modelPlan: ModelPlan,
  source: Float32Array,
  target: Float32Array,
  ranges?: readonly number[],
): void {
  if (source.length !== modelPlan.size || target.length !== modelPlan.size) {
    throw new RangeError(`expected ${modelPlan.size} weights, got ${source.length} and ${target.length}`)
  }
  const { ops } = modelPlan
  if (ranges === undefined) {
    for (let o = 0; o < ops.length; o++) {
      const { tensors } = ops[o]!
      for (let t = 0; t < tensors.length; t++) {
        const { offset, length } = tensors[t]!
        const end = offset + length
        const largest = largestMagnitude(source, offset, end)
        quantizeRange(source, target, offset, end, scaleOf(largest), largest < NORMAL_SCALE_FLOOR)
      }
    }
    return
  }
  let first = 0
  for (let o = 0; o < ops.length; o++) {
    const { tensors } = ops[o]!
    for (let t = 0; t < tensors.length; t++) {
      const { offset, length } = tensors[t]!
      const end = offset + length
      // A range may span tensors, so each tensor starts at the first range that ends inside or after it.
      while (first < ranges.length && ranges[first + 1]! <= offset) first += 2
      let largest = 0
      for (let k = first; k < ranges.length && ranges[k]! < end; k += 2) {
        const from = ranges[k]! > offset ? ranges[k]! : offset
        const to = ranges[k + 1]! < end ? ranges[k + 1]! : end
        const magnitude = largestMagnitude(source, from, to)
        if (magnitude > largest) largest = magnitude
      }
      const scale = scaleOf(largest)
      const clamp = largest < NORMAL_SCALE_FLOOR
      for (let k = first; k < ranges.length && ranges[k]! < end; k += 2) {
        const from = ranges[k]! > offset ? ranges[k]! : offset
        const to = ranges[k + 1]! < end ? ranges[k + 1]! : end
        quantizeRange(source, target, from, to, scale, clamp)
      }
    }
  }
}
