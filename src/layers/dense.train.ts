// `dense` layer: initialisation and hand-written backward pass. Owner: K3.

import type { TrainOp } from '../kit/ops.ts'
import type { DenseLayer } from '../types.ts'

export const denseTrain: TrainOp<DenseLayer> = {
  init() {
    throw new Error('not implemented: K3')
  },
  backward() {
    throw new Error('not implemented: K3')
  },
}
