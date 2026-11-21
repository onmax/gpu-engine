// The only forward pass. The trainer and the CPU runtime both import it. Owner: K2.

import type { OpCache } from './ops.ts'
import type { ModelPlan } from '../types.ts'

/** Walks the plan over `n` tokens of feature rows and returns the logits. Fills one cache per op when given. */
export function forward(
  _plan: ModelPlan,
  _weights: Float32Array,
  _rows: Int32Array,
  _n: number,
  _caches?: OpCache[],
): Float32Array {
  throw new Error('not implemented: K2')
}
