// `embed` layer: plan, forward pass and WGSL template. Owner: L1.

import type { ForwardOp } from '../kit/ops.ts'
import type { EmbedLayer } from '../types.ts'

export const embed: ForwardOp<EmbedLayer> = {
  plan() {
    throw new Error('not implemented: L1')
  },
  forward() {
    throw new Error('not implemented: L1')
  },
  wgsl() {
    throw new Error('not implemented: L1')
  },
}
