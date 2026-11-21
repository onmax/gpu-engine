// Turns a definition into the ordered ops, their tensors and the totals. Owner: K2.

import type { CanonicalDefinition, ModelPlan } from '../types.ts'

/** The plan of a definition: ops, tensor offsets, parameter count, multiply-adds and hash. */
export function plan(_definition: CanonicalDefinition): ModelPlan {
  throw new Error('not implemented: K2')
}
