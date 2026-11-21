// WebGPU device helpers: buffers, pipelines, passes, readback. Owner: K3.

import type { WgslPass } from '../kit/ops.ts'

/** Runs the passes in one command encoder and reads back `outputLength` floats. */
export function runPasses(
  _device: GPUDevice,
  _passes: readonly WgslPass[],
  _weights: Float32Array,
  _input: Int32Array | Float32Array,
  _n: number,
  _outputLength: number,
): Promise<Float32Array> {
  throw new Error('not implemented: K3')
}
