// `tag` head: initialisation, backward pass, gold encoding and loss (softmax cross-entropy per token).

import { engineError } from '../errors.ts'
import type { HeadTrainOp } from '../kit/ops.ts'
import { projectionTrain } from '../kit/projection.train.ts'
import type { TagHead } from '../types.ts'

export const tagTrain: HeadTrainOp<TagHead> = {
  ...projectionTrain,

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
