// The model: what it reads, its layers and its head. SPEC.md says what it is for; a change to that lands there first.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'unit-phrases',
  input: f.tokens({ max: 24, rows: [f.shape(), f.hash({ buckets: 512, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.conv({ taps: 3 }), l.biScan({ size: 8 }), l.dense({ size: 16, activation: 'relu' })],
  head: h.tag({ labels: ['amount', 'from', 'to', 'none'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 8_000, macsPerToken: 2_000 },
})
