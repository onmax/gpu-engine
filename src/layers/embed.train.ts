// `embed` layer: initialisation and hand-written backward pass.

import type { TrainOp } from '../kit/ops.ts'
import type { EmbedLayer } from '../types.ts'
import { embedTensors } from './embed.ts'

/** Tracks unique embedding rows touched during a training step so the trainer only zeroes those rows. */
export interface TouchedRows {
  readonly seen: Uint8Array
  readonly list: Int32Array
  count: number
}

let activeTouchedRows: TouchedRows | undefined

export function createTouchedRows(rows: number): TouchedRows {
  return { seen: new Uint8Array(rows), list: new Int32Array(rows), count: 0 }
}

export function setTouchedRows(tracker: TouchedRows | undefined): TouchedRows | undefined {
  const previous = activeTouchedRows
  activeTouchedRows = tracker
  return previous
}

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
    const { inWidth: slots, outWidth: size, tensors } = op
    const tableTensor = tensors[0]
    const biasTensor = tensors[1]
    if (!tableTensor || !biasTensor) {
      throw new Error(`embed op ${op.index} has ${tensors.length} tensors, expected 2`)
    }
    const table = tableTensor.offset
    const bias = biasTensor.offset
    const rows = tableTensor.shape[0] ?? 0
    const input = cache.get('rows')
    if (!input) throw new Error("embed backward needs 'rows' in the cache; run forward with a cache first")

    const sizeLimit = size - 3
    let o = 0
    for (; o < sizeLimit; o += 4) {
      let s0 = 0
      let s1 = 0
      let s2 = 0
      let s3 = 0
      for (let t = 0; t < n; t++) {
        const dyAt = t * size + o
        s0 += dy[dyAt]!
        s1 += dy[dyAt + 1]!
        s2 += dy[dyAt + 2]!
        s3 += dy[dyAt + 3]!
      }
      grads[bias + o] = grads[bias + o]! + s0
      grads[bias + o + 1] = grads[bias + o + 1]! + s1
      grads[bias + o + 2] = grads[bias + o + 2]! + s2
      grads[bias + o + 3] = grads[bias + o + 3]! + s3
    }
    for (; o < size; o++) {
      let sum = 0
      for (let t = 0; t < n; t++) sum += dy[t * size + o]!
      grads[bias + o] = grads[bias + o]! + sum
    }

    // Each slot adds its token's gradient to its row, so a row repeated within a token or across tokens adds once
    // per occurrence.
    const tracker = activeTouchedRows
    const seen = tracker?.seen
    const list = tracker?.list
    let count = tracker?.count ?? 0
    for (let t = 0; t < n; t++) {
      const inRow = t * slots
      const dyRow = t * size
      for (let s = 0; s < slots; s++) {
        const row = input[inRow + s] ?? -1
        if (row < 0 || row >= rows) continue
        if (seen !== undefined && seen[row] === 0) {
          seen[row] = 1
          list![count++] = row
        }
        const at = table + row * size
        let k = 0
        for (; k < sizeLimit; k += 4) {
          grads[at + k] = grads[at + k]! + dy[dyRow + k]!
          grads[at + k + 1] = grads[at + k + 1]! + dy[dyRow + k + 1]!
          grads[at + k + 2] = grads[at + k + 2]! + dy[dyRow + k + 2]!
          grads[at + k + 3] = grads[at + k + 3]! + dy[dyRow + k + 3]!
        }
        for (; k < size; k++) grads[at + k] = grads[at + k]! + dy[dyRow + k]!
      }
    }
    if (tracker !== undefined) tracker.count = count
    return undefined
  },
}
