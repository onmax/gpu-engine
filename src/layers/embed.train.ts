// `embed` layer: initialisation and hand-written backward pass. Owner: L1.

import type { TrainOp } from '../kit/ops.ts'
import type { EmbedLayer } from '../types.ts'

export const embedTrain: TrainOp<EmbedLayer> = {
  init() {
    throw new Error('not implemented: L1')
  },
  backward() {
    throw new Error('not implemented: L1')
  },
}
