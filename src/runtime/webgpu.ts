// The WebGPU backend: the whole model as one command encoder, one readback. Owner: W1.

import type { FeatureRows, ModelPlan } from '../types.ts'

/** Raw logits for one featurized input on the GPU. */
export function runWebGpu(
  _device: GPUDevice,
  _plan: ModelPlan,
  _weights: Float32Array,
  _rows: FeatureRows,
): Promise<Float32Array> {
  throw new Error('not implemented: W1')
}
