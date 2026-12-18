// The CPU backend: the shared forward pass over the featurized rows. Owner: R1.
// SPEC.md section 9: the CPU forward pass is the trainer's forward pass, the same function from src/kit/forward.ts.

import { forward } from '../kit/forward.ts'
import type { ForwardScratch } from '../kit/forward.ts'
import type { FeatureRows, ModelPlan } from '../types.ts'

/** Raw logits for one featurized input: `count * outWidth` for a tag head, `outWidth` for a pooled or retrieve head. */
export function runCpu(
  plan: ModelPlan,
  weights: Float32Array,
  rows: FeatureRows,
  scratch?: ForwardScratch,
): Float32Array {
  return forward(plan, weights, rows.rows, rows.count, undefined, undefined, scratch)
}
