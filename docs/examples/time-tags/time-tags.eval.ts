import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { ModelOutput } from 'gpu-engine'
import type model from './time-tags.model.ts'

type Tags = ModelOutput<typeof model>

export default defineEval<Tags>({
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset({ seed: 1, minSize: { train: 2_000, dev: 300, test: 300 } }),
  train: { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
  // Exact match: every token tagged right, or the phrase scores 0.
  metric: (pred, gold) => (pred.length === gold.length && pred.every((tag, i) => tag === gold[i]) ? 1 : 0),
  baselines: { none: (input) => tokenize(input).map((): Tags[number] => 'none') },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
})
