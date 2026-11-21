// `tag` head: initialisation, backward pass, gold encoding and loss. Owner: L2.

import type { HeadTrainOp } from '../kit/ops.ts'
import type { TagHead } from '../types.ts'

export const tagTrain: HeadTrainOp<TagHead> = {
  init() {
    throw new Error('not implemented: L2')
  },
  backward() {
    throw new Error('not implemented: L2')
  },
  encodeGold() {
    throw new Error('not implemented: L2')
  },
  loss() {
    throw new Error('not implemented: L2')
  },
}
