import { defineDataset, defineEval, sealed } from 'gpu-engine'
import type { ModelOutput } from 'gpu-engine'
import type model from './color.model.ts'

type Rgb = ModelOutput<typeof model>

export default defineEval<Rgb>({
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset({ seed: 1, minSize: { train: 2_000, dev: 300, test: 300 } }),
  train: { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
  // 1 minus the mean absolute error over the three channels.
  metric: (pred, gold) => 1 - gold.reduce((sum, value, i) => sum + Math.abs((pred[i] ?? 0) - value), 0) / gold.length,
  baselines: { gray: (): Rgb => [0.5, 0.5, 0.5] },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
})
