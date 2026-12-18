// A tag model with seeded int6 weights, encoded the way `promote` writes them, for the runtime tests.

import { defineModel } from '../../src/define.ts'
import { plan } from '../../src/kit/plan.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import type { ModelDefinition } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'

export const tagModel = defineModel({
  name: 'runtime-tag',
  input: {
    kind: 'tokens',
    max: 8,
    rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 32, k: 2 }, { kind: 'flag', name: 'unit' }],
  },
  net: [
    { kind: 'embed', size: 6 },
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 4 },
    { kind: 'dense', size: 5, activation: 'tanh' },
  ],
  head: { kind: 'tag', labels: ['amount', 'unit', 'none'] },
  quant: { kind: 'int6', qatFrom: 0.7 },
  budgets: { brotliBytes: 5_000, macsPerToken: 5_000 },
})

/** A definition whose longest run reaches the threshold: 1 slot * 64 + 64 * 1024 + 1024 * 2 multiply-adds per token. */
export const wideModel: ModelDefinition = {
  name: 'wide',
  input: { kind: 'tokens', max: 1024, rows: [{ kind: 'flag', name: 'on' }] },
  net: [
    { kind: 'embed', size: 64 },
    { kind: 'dense', size: 1024, activation: 'relu' },
  ],
  head: { kind: 'tag', labels: ['a', 'b'] },
  budgets: { brotliBytes: 1_000_000, macsPerToken: 1_000_000 },
}

/** The weights QAT scores (quantized, then dequantized) and the file `encode` writes from them. */
export function seededWeights(
  definition: ModelDefinition = tagModel,
  seed = 1,
): { readonly weights: Float32Array; readonly bytes: Uint8Array } {
  const modelPlan = plan(definition)
  const random = testRandom(seed)
  const raw = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.8)
  const weights = new Float32Array(modelPlan.size)
  if (definition.quant === undefined) weights.set(raw)
  else quantizeInto(modelPlan, raw, weights)
  return { weights, bytes: encode(toWeightsFile(modelPlan, weights)) }
}
