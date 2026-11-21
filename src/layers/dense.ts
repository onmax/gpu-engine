// `dense` layer: plan, forward pass and WGSL template. Owner: K3.

import type { ForwardOp } from '../kit/ops.ts'
import type { DenseLayer } from '../types.ts'

export const dense: ForwardOp<DenseLayer> = {
  plan() {
    throw new Error('not implemented: K3')
  },
  forward() {
    throw new Error('not implemented: K3')
  },
  wgsl() {
    throw new Error('not implemented: K3')
  },
}
