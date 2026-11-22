// Tags every token in a short English time phrase (such as "tomorrow at 5 pm") as `day`, `hour` or `none`.
// Try: remove `'day'` from `head.labels` and check the TypeScript error in `decode.ts`.
import { defineModel, features as f, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'time-tags',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed(20), l.conv({ taps: 3 }), l.biScan(20), l.dense(20, 'relu')],
  head: { kind: 'tag', labels: ['day', 'hour', 'none'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
})
