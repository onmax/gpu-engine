// `retrieve` head: forward pass, WGSL template, the score step and decode. Owner: RH1.
//
// One shared tower: the `net`, then the head's op, which is the `pooled` pool and linear step with `out = size`
// (`poolLinear`), so the input and every table row become a vector of `size` floats through the same weights.
// The score step is an op of its own, with no tensors, run after the tower against the table's row vectors:
//   score[r] = sum over i of query[i] * table[r * size + i]
// Decode ranks the rows by score, highest first, table order on a tie.

import type { HeadForwardOp } from '../kit/ops.ts'
import type { RetrieveHead } from '../types.ts'
import { poolLinear } from './cpu.ts'
import { poolLinearWgsl } from './pooled.ts'
import { rankRows, retrieveDecode, scoreRows, tableIds, topRows } from './retrieve.cpu.ts'

export { rankRows, retrieveDecode, scoreRows, tableIds, topRows }

export { scoreWgsl } from './retrieve.wgsl.ts'

export const retrieve: HeadForwardOp<RetrieveHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,
  // `logits` are the scores of the table rows, one per id.
  decode: retrieveDecode,
}
