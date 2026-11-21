// int6 quantization: one symmetric scale per tensor, levels -31..31. Owner: K2.

import type { ModelPlan } from '../types.ts'

/** Writes the quantized-then-dequantized `source` into `target`, tensor by tensor. */
export function quantizeInto(_plan: ModelPlan, _source: Float32Array, _target: Float32Array): void {
  throw new Error('not implemented: K2')
}
