// The document tower over words and their letter trigrams, which search.ts writes out as extra tokens.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'document-search-subwords',
  input: f.tokens({ max: 192, rows: [f.hash({ buckets: 8192, k: 2 })] }),
  net: [l.embed({ size: 64 })],
  head: h.retrieve({ size: 64 }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 500_000, macsPerToken: 20_000 },
})
