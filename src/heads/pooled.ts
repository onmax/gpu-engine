// `pooled` head: forward pass, WGSL template and decode. Owner: PH1.

import type { HeadForwardOp } from '../kit/ops.ts'
import type { PooledClassHead, PooledValuesHead } from '../types.ts'

export const pooled: HeadForwardOp<PooledClassHead | PooledValuesHead> = {
  forward() {
    throw new Error('not implemented: PH1')
  },
  wgsl() {
    throw new Error('not implemented: PH1')
  },
  decode() {
    throw new Error('not implemented: PH1')
  },
}
