// The CPU backend: featurize, then the shared forward pass. Owner: R1.

import type { FeatureRows, ModelPlan } from '../types.ts'

/** Raw logits for one featurized input. */
export function runCpu(_plan: ModelPlan, _weights: Float32Array, _rows: FeatureRows): Float32Array {
  throw new Error('not implemented: R1')
}
