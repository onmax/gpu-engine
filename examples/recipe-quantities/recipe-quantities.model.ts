// Tags each token of a recipe line: an amount, a unit, or other. `pnpm examples` trains it on the rows of train.ts.
import { defineModel, features as f, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'recipe-quantities',
  input: f.tokens({ max: 24, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed(12), l.conv({ taps: 3 }), l.biScan(12), l.dense(12, 'relu')],
  head: { kind: 'tag', labels: ['amount', 'unit', 'other'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 6_000, macsPerToken: 3_000 },
})
