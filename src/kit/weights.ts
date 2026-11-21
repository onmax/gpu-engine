// The binary weights format (SPEC.md section 5). Owner: K2.

import type { ModelPlan, WeightsFile } from '../types.ts'

/** Quantizes a weights array into the tensors of a weights file. */
export function toWeightsFile(_plan: ModelPlan, _weights: Float32Array): WeightsFile {
  throw new Error('not implemented: K2')
}

/** The float32 weights array the forward pass reads. */
export function dequantize(_file: WeightsFile, _plan: ModelPlan): Float32Array {
  throw new Error('not implemented: K2')
}

/** Writes a weights file. `encode(decode(bytes))` is byte-identical. */
export function encode(_file: WeightsFile): Uint8Array {
  throw new Error('not implemented: K2')
}

/** Reads a weights file. Throws `WEIGHTS_FORMAT_INVALID`, `WEIGHTS_VERSION_UNSUPPORTED` or `WEIGHTS_DEFINITION_MISMATCH`. */
export function decode(_bytes: Uint8Array): WeightsFile {
  throw new Error('not implemented: K2')
}
