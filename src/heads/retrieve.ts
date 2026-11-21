// `retrieve` head: plan, forward pass, WGSL template and decode. Owner: RH1.

import type { HeadForwardOp } from '../kit/ops.ts'
import type { RetrieveHead } from '../types.ts'

export const retrieve: HeadForwardOp<RetrieveHead> = {
  plan() {
    throw new Error('not implemented: RH1')
  },
  forward() {
    throw new Error('not implemented: RH1')
  },
  wgsl() {
    throw new Error('not implemented: RH1')
  },
  decode() {
    throw new Error('not implemented: RH1')
  },
}
