// The one featurizer: trainer, CPU runtime and WebGPU runtime all use these rows. Owner: K1.

import type { FeatureRows, ModelInput, RowLayout, TokensInput } from '../types.ts'

/** The slots and embedding rows each feature row owns. */
export function rowLayout(_input: TokensInput): RowLayout {
  throw new Error('not implemented: K1')
}

/** Feature rows for at most `input.max` tokens, `-1` in empty slots. */
export function featurize(_input: TokensInput, _value: ModelInput): FeatureRows {
  throw new Error('not implemented: K1')
}
