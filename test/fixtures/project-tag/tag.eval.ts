// The evaluation of the minimal tag model. Data lives in data/train, data/dev and the sealed set.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'

type Tags = readonly string[]

function rules(input: string): Tags {
  return tokenize(input).map(({ text }) =>
    /^\p{Nd}+$/u.test(text) ? 'number' : /^\p{Lu}/u.test(text) ? 'name' : 'other',
  )
}

function accuracy(pred: Tags, gold: Tags): number {
  if (gold.length === 0) return pred.length === 0 ? 1 : 0
  let hits = 0
  for (const [index, label] of gold.entries()) if (pred[index] === label) hits++
  return hits / Math.max(gold.length, pred.length)
}

export default defineEval<Tags, string, Tags>({
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Tags>({
    seed: 1,
    minSize: { train: 40, dev: 12, test: 12 },
    vocabulary: (example) =>
      (typeof example.input === 'string' ? example.input : example.input.text).match(/\p{Lu}\p{L}*/gu) ?? [],
  }),
  train: { seeds: [1], epochs: 30, batch: 8, learningRate: 0.02, warmup: 0.1, budgetSeconds: 20 },
  metric: accuracy,
  decode: (raw) => raw,
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
})
