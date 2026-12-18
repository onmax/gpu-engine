// The model: what it reads, its layers and its head. SPEC.md says what it is for; a change to that lands there first.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'NEW_MODEL_NAME',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 256, k: 2 })] }),
  net: [l.embed({ size: 12 }), l.conv({ taps: 3 }), l.dense({ size: 12, activation: 'relu' })],
  head: h.pooled({ labels: ['positive', 'negative'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 6_000, macsPerToken: 1_000 },
})
