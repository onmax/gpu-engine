// The trainer: seeds, epochs, QAT, budget, best and last checkpoints. Owner: T1.

import type { Example, ModelDefinition, TrainOptions, TrainResult } from '../types.ts'

/** Examples per split for one training run. */
export interface TrainData {
  readonly train: readonly Example[]
  readonly dev: readonly Example[]
}

/** Trains every seed in turn inside the wall-clock budget and returns the best dev checkpoint, quantized. */
export function train(_definition: ModelDefinition, _data: TrainData, _options: TrainOptions): Promise<TrainResult> {
  throw new Error('not implemented: T1')
}
