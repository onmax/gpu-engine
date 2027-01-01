import { ensurePlanDiagnostics } from '../runtime-errors.ts'
import { plan as buildPlan, planTensors } from './plan-core.ts'
import type { CanonicalDefinition, ModelPlan } from '../types.ts'

export * from './plan-core.ts'

/** Keep diagnostic text reachable even when a consumer bundles only the harness planner. */
export function plan(definition: CanonicalDefinition): ModelPlan {
  ensurePlanDiagnostics()
  return buildPlan(definition)
}

/**
 * Packed int6 bytes outside the embedding table above this many times `budgets.brotliBytes` cannot fit the budget.
 * Measured in test/kit/quant.test.ts: Brotli shrinks packed int6 of trained-like tensors to 0.97 (Gaussian), 0.87
 * (Laplace) and 0.57 (Student t, 3 degrees of freedom) of its size. The embedding table is left out: hashed rows no
 * token reaches stay zero, and a table with two thirds of its rows zero shrinks to 0.39.
 */
export const BROTLI_BUDGET_FACTOR = 2

/** Packed int6 bytes of every tensor except the embedding table: a floor under the Brotli size of any trained file. */
export function budgetFloorBytes(modelPlan: ModelPlan): number {
  return planTensors(modelPlan)
    .filter((tensor) => !tensor.name.endsWith('.embed.table'))
    .reduce((total, tensor) => total + Math.ceil((tensor.length * 6) / 8), 0)
}
