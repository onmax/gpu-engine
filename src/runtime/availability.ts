// `availability`: which backend `auto` would run a model on, without loading weights or opening a device. Kept in its
// own module so shipped models that import only `loadModel` drop it under `sideEffects: false`.

import { plan as planOf } from '../kit/plan.ts'
import { engineError } from '../load-errors.ts'
import type { Availability, AvailabilityOptions, ModelDefinition, ModelPlan } from '../types.ts'
import { autoCpu, autoTarget, describe, NO_TARGET, targetOf, toRunError, type Target } from './load.ts'

/**
 * The `auto` choice for a definition before its weights load: rules 1 and 2 and the adapter half of rule 3, without
 * opening a device. A caller's device skips the adapter. A definition that cannot be planned answers the CPU with its
 * code.
 */
async function autoAvailability(definition: ModelDefinition | undefined, target: Target): Promise<Availability> {
  if (target.kind === 'none') return autoCpu('no WebGPU entry point', target.why)
  let modelPlan: ModelPlan
  try {
    if (typeof definition !== 'object' || definition === null) {
      throw engineError('RUN_FAILED', `definition is ${describe(definition)}, expected a model definition`)
    }
    // A definition from plain JavaScript is checked by `plan`, which throws a coded error for a bad field.
    modelPlan = planOf(definition)
  } catch (error) {
    const { code, message } = toRunError(error)
    return { backend: 'cpu', reason: `auto cannot choose for this definition, so it answers cpu: ${code}: ${message}` }
  }
  const choice = await autoTarget(target, modelPlan)
  if (choice.kind === 'cpu') return choice.chosen
  const { threshold } = choice
  const rule = target.kind === 'device' ? 'WebGPU device given' : 'WebGPU adapter found'
  const from = Math.ceil(threshold.macs / modelPlan.macsPerToken)
  return {
    backend: 'webgpu',
    reason: `auto chose webgpu by the rule "${rule}": the model opens WebGPU and picks per run, webgpu from ${from} tokens (${modelPlan.macsPerToken} multiply-adds per token * tokens >= ${threshold.name} = ${threshold.macs}), cpu below`,
  }
}

/**
 * Which backend `auto` would run a model of `options.definition` on, and the rule that chose it, without loading
 * weights or opening a device. Never rejects.
 */
export async function availability(options: AvailabilityOptions): Promise<Availability> {
  const settings: Partial<AvailabilityOptions> = options ?? {}
  try {
    return await autoAvailability(settings.definition, targetOf(settings))
  } catch {
    return autoAvailability(settings.definition, NO_TARGET)
  }
}
