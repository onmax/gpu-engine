// Ranks the commands in table.jsonl for a typed query, through one tower shared by the query and every command.
// `pnpm examples` trains it on the queries of train.ts.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'command-search',
  input: f.tokens({ max: 12, rows: [f.shape(), f.hash({ buckets: 256, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.dense({ size: 16, activation: 'tanh' })],
  head: h.retrieve({ size: 16 }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 8_000, macsPerToken: 2_000 },
})
