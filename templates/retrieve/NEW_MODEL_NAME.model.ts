// The model: what it reads, its layers and its head. SPEC.md says what it is for; a change to that lands there first.
// A retrieve head scores the input against every row of the table with one shared tower.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'NEW_MODEL_NAME',
  input: f.tokens({ max: 12, rows: [f.shape(), f.hash({ buckets: 256, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.dense({ size: 16, activation: 'tanh' })],
  head: h.retrieve({ size: 16 }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 8_000, macsPerToken: 1_000 },
})
