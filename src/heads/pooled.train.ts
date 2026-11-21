// `pooled` head: initialisation, backward pass, gold encoding and loss. Owner: PH1.

import type { HeadTrainOp } from '../kit/ops.ts'
import type { PooledClassHead, PooledValuesHead } from '../types.ts'

export const pooledTrain: HeadTrainOp<PooledClassHead | PooledValuesHead> = {
  init() {
    throw new Error('not implemented: PH1')
  },
  backward() {
    throw new Error('not implemented: PH1')
  },
  encodeGold() {
    throw new Error('not implemented: PH1')
  },
  loss() {
    throw new Error('not implemented: PH1')
  },
}
