// int6 quantization: one symmetric scale per tensor, levels -31..31. Owner: K2.
// QAT (straight-through) and `toWeightsFile` both go through these functions, so the quantized weights the trainer
// scores are bitwise the weights the runtime decodes.

import { planTensors } from './plan.ts'
import type { ModelPlan } from '../types.ts'

/** The largest int6 level. Levels run from `-INT6_LEVELS` to `INT6_LEVELS`. */
export const INT6_LEVELS = 31

/**
 * The largest int6 scale: the largest float32 whose `float32(31 * scale)` is finite (bits `0x7d042107`). Only the
 * largest float32 as a tensor's largest magnitude rounds to a scale above it, one float32 step higher.
 */
export const MAX_INT6_SCALE = 1.0976848951050486e37

/** The largest magnitude of `values` from `from` up to, not including, `end`. Throws for a value that is not finite. */
function largestMagnitude(values: Float32Array, from: number, end: number): number {
  let largest = 0
  for (let index = from; index < end; index++) {
    const value = values[index]!
    if (!Number.isFinite(value)) throw new RangeError(`weight ${index} is ${value}, not a finite number`)
    const abs = value < 0 ? -value : value
    if (abs > largest) largest = abs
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

/** Quantizes and dequantizes `source` into `target` at one scale, from `from` up to, not including, `end`. */
function quantizeRange(source: Float32Array, target: Float32Array, from: number, end: number, scale: number): void {
  if (scale === 0) {
    target.fill(0, from, end)
    return
  }
  for (let index = from; index < end; index++) {
    const value = source[index]!
    if (value === 0) {
      target[index] = 0
      continue
    }
    const rounded = Math.round(value / scale)
    const level = rounded < -INT6_LEVELS ? -INT6_LEVELS : rounded > INT6_LEVELS ? INT6_LEVELS : rounded
    target[index] = level === 0 ? 0 : level * scale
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
  ranges: Int32Array = Int32Array.of(0, modelPlan.size),
): void {
  if (source.length !== modelPlan.size || target.length !== modelPlan.size) {
    throw new RangeError(`expected ${modelPlan.size} weights, got ${source.length} and ${target.length}`)
  }
  let first = 0
  for (const { offset, length } of planTensors(modelPlan)) {
    const end = offset + length
    // A range may span tensors, so each tensor starts at the first range that ends inside or after it.
    while (first < ranges.length && ranges[first + 1]! <= offset) first += 2
    let largest = 0
    for (let k = first; k < ranges.length && ranges[k]! < end; k += 2) {
      const magnitude = largestMagnitude(source, Math.max(ranges[k]!, offset), Math.min(ranges[k + 1]!, end))
      if (magnitude > largest) largest = magnitude
    }
    const scale = scaleOf(largest)
    for (let k = first; k < ranges.length && ranges[k]! < end; k += 2) {
      quantizeRange(source, target, Math.max(ranges[k]!, offset), Math.min(ranges[k + 1]!, end), scale)
    }
  }
}
