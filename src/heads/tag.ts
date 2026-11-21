// `tag` head: forward pass, WGSL template and decode. Owner: L2.

import type { HeadForwardOp } from '../kit/ops.ts'
import type { TagHead } from '../types.ts'

export const tag: HeadForwardOp<TagHead> = {
  forward() {
    throw new Error('not implemented: L2')
  },
  wgsl() {
    throw new Error('not implemented: L2')
  },
  decode() {
    throw new Error('not implemented: L2')
  },
}
