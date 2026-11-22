// Predicts three numeric RGB channels from 0 to 1 for a color description (such as "deep sea green") using a `pooled` values head.
// Try: swap `outputs: 3` for `labels: ['red', 'green', 'blue']` and watch `decode.ts` fail typechecking.
import { defineModel, features as f, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'color',
  input: f.tokens({ max: 8, rows: [f.hash({ buckets: 256, k: 2 })] }),
  net: [l.embed(16), l.biScan(16), l.dense(16, 'tanh')],
  head: { kind: 'pooled', outputs: 3 },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 6_000, macsPerToken: 2_500 },
})
