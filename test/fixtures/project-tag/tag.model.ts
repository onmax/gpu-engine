// A minimal tag model for the harness tests: each token is a number, a name or other.
// `gpu-engine` resolves to src/index.ts in this repository's tests (vite.config.ts alias, tsconfig paths) and to the
// built package when a copy of this folder has `node_modules/gpu-engine` (the M2 milestone check).
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'project-tag',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 64, k: 2 })] }),
  net: [l.embed({ size: 8 }), l.conv({ taps: 3 }), l.dense({ size: 8, activation: 'relu' })],
  head: h.tag({ labels: ['number', 'name', 'other'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 4_000, macsPerToken: 1_000 },
})
