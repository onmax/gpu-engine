// `pooled` head: initialisation, backward pass, gold encoding and loss.
// Class form: softmax cross-entropy over the labels. Values form: mean squared error over the outputs.

import { engineError } from '../errors.ts'
import type { HeadTrainOp, OpCache } from '../kit/ops.ts'
import type { OpPlan, Random } from '../types.ts'
import { pooledTensors, type PooledHead } from './pooled.ts'

function cached(cache: OpCache, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`the pool backward pass needs '${name}' in the cache; run forward with a cache first`)
  return value
}

/**
 * Gradient of the input [n, inWidth] from the gradient of the pooled vector (`2 * inWidth`): the mean half spreads
 * evenly, `dPooled[i] / n` to every token; the max half goes whole to the token in `argmax[i]`, the first token that
 * holds the max, and to no other token, also on a tie.
 */
export function poolBackward(
  dPooled: ArrayLike<number>,
  argmax: ArrayLike<number>,
  n: number,
  inWidth: number,
): Float32Array {
  const dx = new Float32Array(n * inWidth)
  for (let i = 0; i < inWidth; i++) {
    const spread = (dPooled[i] ?? 0) / n
    for (let t = 0; t < n; t++) dx[t * inWidth + i] = spread
    const winner = argmax[i] ?? -1
    if (winner >= 0 && winner < n) {
      dx[winner * inWidth + i] = spread + (dPooled[inWidth + i] ?? 0)
    }
  }
  return dx
}

/** Glorot uniform weights over [out, 2 * in], zero biases. */
export function poolLinearInit(op: OpPlan, w: Float32Array, random: Random): void {
  const { inWidth, outWidth } = op
  const width = 2 * inWidth
  const { weight, bias } = pooledTensors(op)
  const limit = Math.sqrt(6 / (width + outWidth))
  for (let k = 0; k < outWidth * width; k++) w[weight + k] = (random() * 2 - 1) * limit
  w.fill(0, bias, bias + outWidth)
}

let dPooledScratch = new Float64Array(0)

/** Adds the linear step's gradients into `grads` and returns the input gradient through the pool. */
export function poolLinearBackward(
  op: OpPlan,
  w: Float32Array,
  grads: Float32Array,
  cache: OpCache,
  dy: Float32Array,
  n: number,
): Float32Array {
  const { inWidth, outWidth } = op
  const width = 2 * inWidth
  const { weight, bias } = pooledTensors(op)
  const vector = cached(cache, 'pooled')
  const argmax = cached(cache, 'argmax')
  if (dPooledScratch.length < width) dPooledScratch = new Float64Array(width)
  const dPooled = dPooledScratch
  dPooled.fill(0, 0, width)
  const widthLimit = width - 3
  for (let o = 0; o < outWidth; o++) {
    const d = dy[o]!
    if (d === 0) continue
    grads[bias + o] = grads[bias + o]! + d
    const wRow = weight + o * width
    let j = 0
    for (; j < widthLimit; j += 4) {
      grads[wRow + j] = grads[wRow + j]! + d * vector[j]!
      dPooled[j] = dPooled[j]! + w[wRow + j]! * d
      grads[wRow + j + 1] = grads[wRow + j + 1]! + d * vector[j + 1]!
      dPooled[j + 1] = dPooled[j + 1]! + w[wRow + j + 1]! * d
      grads[wRow + j + 2] = grads[wRow + j + 2]! + d * vector[j + 2]!
      dPooled[j + 2] = dPooled[j + 2]! + w[wRow + j + 2]! * d
      grads[wRow + j + 3] = grads[wRow + j + 3]! + d * vector[j + 3]!
      dPooled[j + 3] = dPooled[j + 3]! + w[wRow + j + 3]! * d
    }
    for (; j < width; j++) {
      grads[wRow + j] = grads[wRow + j]! + d * vector[j]!
      dPooled[j] = dPooled[j]! + w[wRow + j]! * d
    }
  }
  return poolBackward(dPooled, argmax, n, inWidth)
}

export const pooledTrain: HeadTrainOp<PooledHead> = {
  init: poolLinearInit,
  backward: poolLinearBackward,

  // Class form: one head label, encoded as its index. Values form: `outputs` finite numbers, kept as doubles.
  encodeGold(head, gold) {
    if ('outputs' in head) {
      if (typeof gold === 'string' || gold.length !== head.outputs) {
        throw engineError('DATA_ROW_INVALID', `a pooled values head needs \`gold\` as ${head.outputs} numbers`)
      }
      const values: readonly unknown[] = gold
      const encoded = new Float64Array(head.outputs)
      for (const [index, value] of values.entries()) {
        if (typeof value !== 'number' || !Number.isFinite(value)) {
          throw engineError('DATA_ROW_INVALID', `gold[${index}] is not a finite number`)
        }
        encoded[index] = value
      }
      return encoded
    }
    if (typeof gold !== 'string') {
      throw engineError('DATA_ROW_INVALID', 'a pooled class head needs `gold` as one label')
    }
    const position = head.labels.indexOf(gold)
    if (position < 0) {
      throw engineError('DATA_LABEL_UNKNOWN', `gold is not one of the ${head.labels.length} head labels`)
    }
    return Int32Array.of(position)
  },

  // Class: -log softmax(logits)[gold], dLogits = softmax - onehot.
  // Values: mean over the outputs of (logit - gold)^2, dLogits = 2 * (logit - gold) / outputs.
  loss(head, logits, gold) {
    if ('outputs' in head) {
      const width = head.outputs
      if (logits.length < width) throw new RangeError(`expected ${width} logits, got ${logits.length}`)
      if (gold.length < width) throw new RangeError(`expected ${width} gold values, got ${gold.length}`)
      const dLogits = new Float32Array(width)
      let total = 0
      for (let o = 0; o < width; o++) {
        const difference = (logits[o] ?? 0) - (gold[o] ?? 0)
        total += difference * difference
        dLogits[o] = (2 * difference) / width
      }
      return { loss: total / width, dLogits }
    }
    const width = head.labels.length
    if (logits.length < width) throw new RangeError(`expected ${width} logits, got ${logits.length}`)
    if (gold.length < 1) throw new RangeError('expected one gold label')
    const target = gold[0] ?? 0
    let max = Number.NEGATIVE_INFINITY
    for (let l = 0; l < width; l++) max = Math.max(max, logits[l] ?? 0)
    let sum = 0
    for (let l = 0; l < width; l++) sum += Math.exp((logits[l] ?? 0) - max)
    const dLogits = new Float32Array(width)
    for (let l = 0; l < width; l++) {
      dLogits[l] = Math.exp((logits[l] ?? 0) - max) / sum - (l === target ? 1 : 0)
    }
    // Subtract within the shift: adding `max` back first rounds `log(sum)` away when `max` is large.
    return { loss: Math.log(sum) - ((logits[target] ?? 0) - max), dLogits }
  },
}
