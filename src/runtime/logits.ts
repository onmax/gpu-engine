// Internal `runLogits` for parity and inspect. Kept in its own module so shipped models that import only `loadModel`
// never bundle it.

import { scoreRows } from '../heads/retrieve.cpu.ts'
import { featurize } from '../kit/featurize.ts'
import { diagnostic } from '../load-errors.ts'
import type { Model, ModelInput, RunResult } from '../types.ts'
import { runCpu } from './cpu.ts'
import { destroyed, destroyedError, outputLogitCount, runGpuOrOpen, states, toRunError } from './load.ts'

/** Raw logits of one run, before the head decodes them, and the number of tokens they cover. */
export interface RawLogits {
  readonly logits: Float32Array
  readonly count: number
}

/**
 * Raw logits of one run on a model from `loadModel`, for the parity harness. Internal: not exported from the package
 * entry. Always the whole forward pass: it neither reads nor changes what `run` keeps of the previous run. Never throws.
 */
export async function runLogits(model: Model, input: ModelInput): Promise<RunResult<RawLogits>> {
  const state = states.get(model)
  if (state === undefined) {
    return [diagnostic('RUN_FAILED', 'runLogits was given an object that loadModel did not return'), undefined]
  }
  if (destroyed.has(model)) return [destroyedError(), undefined]
  if (!state.ok) return [state.error, undefined]
  try {
    const rows = featurize(state.plan.definition.input, input)
    const [error, gpuLogits] = await runGpuOrOpen(state, rows, ++state.started)
    if (error) return [error, undefined]
    if (gpuLogits !== undefined) return [undefined, { logits: gpuLogits, count: rows.count }]
    const { table, plan } = state
    const out = runCpu(plan, state.weights, rows)
    const logits =
      table === undefined
        ? out.slice(0, outputLogitCount(plan, rows.count, table))
        : scoreRows(out, table.vectors, table.rows, table.size)
    return [undefined, { logits, count: rows.count }]
  } catch (error) {
    return [toRunError(error), undefined]
  }
}
