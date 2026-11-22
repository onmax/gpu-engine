// A minimal retrieve model for the harness tests: a query is matched to one row of data/table.jsonl through one tower.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'project-retrieve',
  input: f.tokens({ max: 8, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed({ size: 12 }), l.dense({ size: 12, activation: 'tanh' })],
  head: h.retrieve({ size: 12 }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 6_000, macsPerToken: 2_000 },
})
