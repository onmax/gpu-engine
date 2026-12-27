import { ensurePlanDiagnostics } from '../runtime-errors.ts'
import { plan as buildPlan } from './plan-core.ts'
import type { CanonicalDefinition, ModelPlan } from '../types.ts'

export * from './plan-core.ts'

/** Keep diagnostic text reachable even when a consumer bundles only the harness planner. */
export function plan(definition: CanonicalDefinition): ModelPlan {
  ensurePlanDiagnostics()
  return buildPlan(definition)
}
