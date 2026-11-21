// `biScan` layer: initialisation and hand-written backward pass. Owner: L2.

import type { TrainOp } from '../kit/ops.ts'
import type { BiScanLayer } from '../types.ts'

export const biScanTrain: TrainOp<BiScanLayer> = {
  init() {
    throw new Error('not implemented: L2')
  },
  backward() {
    throw new Error('not implemented: L2')
  },
}
