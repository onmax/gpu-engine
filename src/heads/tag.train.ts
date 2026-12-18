// `tag` head: initialisation, backward pass, gold encoding and loss (softmax cross-entropy per token).

import { engineError } from '../errors.ts'
import type { HeadTrainOp, OpCache } from '../kit/ops.ts'
import type { TagHead } from '../types.ts'
import { tagTensors } from './tag.ts'

function cached(cache: OpCache, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`tag backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

export const tagTrain: HeadTrainOp<TagHead> = {
  // Glorot uniform weights, zero biases.
  init(op, w, random) {
    const { inWidth, outWidth } = op
    const { weight, bias } = tagTensors(op)
    const limit = Math.sqrt(6 / (inWidth + outWidth))
    for (let k = 0; k < outWidth * inWidth; k++) w[weight + k] = (random() * 2 - 1) * limit
    w.fill(0, bias, bias + outWidth)
  },

  backward(op, w, grads, cache, dy, n) {
    const { inWidth, outWidth } = op
    const { weight, bias } = tagTensors(op)
    const x = cached(cache, 'x')
    for (let l = 0; l < outWidth; l++) {
      let biasSum = 0
      for (let t = 0; t < n; t++) biasSum += dy[t * outWidth + l] ?? 0
      grads[bias + l] = (grads[bias + l] ?? 0) + biasSum
      const wRow = weight + l * inWidth
      for (let i = 0; i < inWidth; i++) {
        let sum = 0
        for (let t = 0; t < n; t++) sum += (dy[t * outWidth + l] ?? 0) * (x[t * inWidth + i] ?? 0)
        grads[wRow + i] = (grads[wRow + i] ?? 0) + sum
      }
    }
    const dx = new Float32Array(n * inWidth)
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < inWidth; i++) {
        let sum = 0
        for (let l = 0; l < outWidth; l++) sum += (w[weight + l * inWidth + i] ?? 0) * (dy[t * outWidth + l] ?? 0)
        dx[t * inWidth + i] = sum
      }
    }
    return dx
  },

  // One label per token of the tokenized text, counted before the cut at `input.max`. Every label is checked; the ones
  // past `count` belong to the cut tokens and are dropped with them.
  encodeGold(head, gold, { count, tokens }) {
    if (!Array.isArray(gold)) throw engineError('DATA_ROW_INVALID', 'a tag head needs `gold` as an array of labels')
    if (gold.length !== tokens) {
      throw engineError('DATA_ROW_INVALID', `\`gold\` has ${gold.length} labels for ${tokens} tokens`)
    }
    const index = new Map(head.labels.map((label, position) => [label, position]))
    const labels: readonly unknown[] = gold
    const encoded = new Int32Array(count)
    for (const [t, label] of labels.entries()) {
      const position = typeof label === 'string' ? index.get(label) : undefined
      if (position === undefined) {
        throw engineError('DATA_LABEL_UNKNOWN', `gold[${t}] is not one of the ${head.labels.length} head labels`)
      }
      if (t < count) encoded[t] = position
    }
    return encoded
  },

  // Mean over the n tokens of -log softmax(logits[t])[gold[t]]; dLogits[t] = (softmax(logits[t]) - onehot) / n.
  loss(head, logits, gold, n) {
    const width = head.labels.length
    const dLogits = new Float32Array(n * width)
    if (n === 0) return { loss: 0, dLogits }
    if (logits.length < n * width) throw new RangeError(`expected ${n * width} logits, got ${logits.length}`)
    if (gold.length < n) throw new RangeError(`expected ${n} gold labels, got ${gold.length}`)
    let total = 0
    for (let t = 0; t < n; t++) {
      const row = t * width
      let max = Number.NEGATIVE_INFINITY
      for (let l = 0; l < width; l++) max = Math.max(max, logits[row + l] ?? 0)
      let sum = 0
      for (let l = 0; l < width; l++) sum += Math.exp((logits[row + l] ?? 0) - max)
      const target = gold[t] ?? 0
      // Subtract within the shift: adding `max` back first rounds `log(sum)` away when `max` is large.
      total += Math.log(sum) - ((logits[row + target] ?? 0) - max)
      for (let l = 0; l < width; l++) {
        const probability = Math.exp((logits[row + l] ?? 0) - max) / sum
        dLogits[row + l] = (probability - (l === target ? 1 : 0)) / n
      }
    }
    return { loss: total / n, dLogits }
  },
}
