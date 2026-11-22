import { defineDataset, defineEval, sealed } from 'gpu-engine'
import type { ModelOutput } from 'gpu-engine'
import type model from './intent.model.ts'

type Intent = ModelOutput<typeof model>

export default defineEval<Intent>({
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset({ seed: 1, minSize: { train: 2_000, dev: 300, test: 300 } }),
  train: { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  baselines: { alwaysHelp: (): Intent => 'help' },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
})
