// `retrieve` head: initialisation, backward pass, gold encoding and loss. Owner: RH1.

import type { HeadTrainOp } from '../kit/ops.ts'
import type { RetrieveHead } from '../types.ts'

export const retrieveTrain: HeadTrainOp<RetrieveHead> = {
  init() {
    throw new Error('not implemented: RH1')
  },
  backward() {
    throw new Error('not implemented: RH1')
  },
  encodeGold() {
    throw new Error('not implemented: RH1')
  },
  loss() {
    throw new Error('not implemented: RH1')
  },
}
