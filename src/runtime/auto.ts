// The `auto` backend rule. Owner: W1; P0 sets the measured threshold.

import type { Availability, ModelPlan } from '../types.ts'

/** Picks the backend for `tokens` tokens and names the rule and the numbers in `reason`. */
export function chooseBackend(_plan: ModelPlan, _tokens: number, _webgpu: boolean): Availability {
  throw new Error('not implemented: W1')
}
