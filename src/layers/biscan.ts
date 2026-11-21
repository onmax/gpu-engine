// `biScan` layer: plan, forward pass and WGSL template. Owner: L2.

import type { ForwardOp } from '../kit/ops.ts'
import type { BiScanLayer } from '../types.ts'

export const biScan: ForwardOp<BiScanLayer> = {
  plan() {
    throw new Error('not implemented: L2')
  },
  forward() {
    throw new Error('not implemented: L2')
  },
  wgsl() {
    throw new Error('not implemented: L2')
  },
}
