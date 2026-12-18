// The model: what it reads, its layers and its head. SPEC.md says what it is for; a change to that lands there first.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'month-range',
  input: f.tokens({ max: 24, rows: [f.shape(), f.hash({ buckets: 384, k: 3 })] }),
  net: [l.embed({ size: 10 }), l.conv({ taps: 3 }), l.biScan({ size: 6 }), l.dense({ size: 14, activation: 'relu' })],
  head: h.tag({
    labels: [
      'past',
      'future',
      'this',
      'count',
      'unit',
      'month',
      'year',
      'quarter',
      'half',
      'season',
      'sep',
      'since',
      'until',
      'ytd',
      'all',
      'other',
    ],
  }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 6_000, macsPerToken: 1_000 },
})
