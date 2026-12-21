// `dense` layer: forward pass and WGSL template. The reference op for the contract in src/kit/ops.ts.
//
// y[t, o] = act(b[o] + sum over i of W[o, i] * x[t, i]), with W of shape [size, inWidth].

import type { ForwardOp } from '../kit/ops.ts'
import { projectionWgsl } from '../kit/projection.ts'
import type { DenseLayer } from '../types.ts'
import { denseForward } from './cpu.ts'

export { denseForward }
export { projectionTensors as denseTensors } from '../kit/projection.ts'

export const dense: ForwardOp<DenseLayer> = {
  forward: denseForward,
  wgsl: projectionWgsl,
}
