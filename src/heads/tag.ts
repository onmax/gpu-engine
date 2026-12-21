// `tag` head: forward pass, WGSL template and decode.
//
// logits[t, l] = b[l] + sum over i of W[l, i] * x[t, i], with W of shape [labels, inWidth]. Decode is the argmax per
// token; softmax stays on the CPU and only the training loss uses it.

import type { HeadForwardOp } from '../kit/ops.ts'
import { projectionWgsl } from '../kit/projection.ts'
import type { TagHead } from '../types.ts'
import { tagDecode, tagForward } from './cpu.ts'

export { tagDecode, tagForward }
export { projectionTensors as tagTensors } from '../kit/projection.ts'

export const tag: HeadForwardOp<TagHead> = {
  forward: tagForward,
  wgsl: projectionWgsl,
  decode: tagDecode,
}
