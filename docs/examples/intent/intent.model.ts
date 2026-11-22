// Classifies a short request (such as "book a table for two") into one of four intent labels using a `pooled` head.
// Try: add `'refund'` to `head.labels` and see `decode.ts` require a route for it.
import { defineModel, features as f, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'intent',
  input: f.tokens({ max: 24, rows: [f.shape(), f.hash({ buckets: 256, k: 2 })] }),
  net: [l.embed(16), l.conv({ taps: 3 }), l.dense(16, 'relu')],
  head: { kind: 'pooled', labels: ['greet', 'book', 'cancel', 'help'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 6_000, macsPerToken: 2_000 },
})
