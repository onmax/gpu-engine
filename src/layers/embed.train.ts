// `embed` layer: initialisation and hand-written backward pass.

import type { TrainOp } from '../kit/ops.ts'
import type { EmbedLayer } from '../types.ts'
import { embedTensors } from './embed.ts'

export const embedTrain: TrainOp<EmbedLayer> = {
  // The table starts at zero, so a row no training token reaches, such as an unseen hash bucket, adds nothing at run
  // time. The bias starts uniform in [-0.1, 0.1): an all-zero embed feeds zeros forward, and a `relu` after it then
  // sits at its kink with slope 0, so no gradient would ever reach the table.
  init(op, w, random) {
    const { table, bias, rows } = embedTensors(op)
    w.fill(0, table, table + rows * op.outWidth)
    for (let o = 0; o < op.outWidth; o++) w[bias + o] = (random() * 2 - 1) * 0.1
  },

  backward(op, _w, grads, cache, dy, n) {
    const { inWidth: slots, outWidth: size } = op
    const { table, bias, rows } = embedTensors(op)
    const input = cache.get('rows')
    if (!input) throw new Error("embed backward needs 'rows' in the cache; run forward with a cache first")

    for (let o = 0; o < size; o++) {
      let sum = 0
      for (let t = 0; t < n; t++) sum += dy[t * size + o] ?? 0
      grads[bias + o] = (grads[bias + o] ?? 0) + sum
    }

    // Each slot adds its token's gradient to its row, so a row repeated within a token or across tokens adds once
    // per occurrence.
    for (let t = 0; t < n; t++) {
      for (let s = 0; s < slots; s++) {
        const row = input[t * slots + s] ?? -1
        if (row < 0 || row >= rows) continue
        const at = table + row * size
        for (let o = 0; o < size; o++) grads[at + o] = (grads[at + o] ?? 0) + (dy[t * size + o] ?? 0)
      }
    }
    return undefined
  },
}
