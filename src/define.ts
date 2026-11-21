// defineModel, defineEval, defineDataset and the builders. Builders: K1. Model validation: K2.

import { engineError } from './errors.ts'
import type {
  Activation,
  BiScanLayer,
  ConvLayer,
  DatasetDefinition,
  DenseLayer,
  EmbedLayer,
  EvalDefinition,
  FeatureRow,
  Int6Quantization,
  ModelDefinition,
  SealedSet,
  TokensInput,
} from './types.ts'

/** Types a model definition. Returns its argument unchanged. */
export function defineModel<const D extends ModelDefinition>(definition: D): D {
  return definition
}

/** Types an evaluation definition and checks its set folders. Returns its argument unchanged. */
export function defineEval<Output, Input = string, Raw = unknown>(
  definition: EvalDefinition<Output, Input, Raw>,
): EvalDefinition<Output, Input, Raw> {
  const { sets } = definition
  const folders = [
    ['train', sets.train, 'data/train/'],
    ['dev', sets.dev, 'data/dev/'],
    ['test', sets.test.path, 'data/test/'],
  ] as const
  for (const [set, path, folder] of folders) {
    if (!path.startsWith(folder)) {
      throw engineError('DEFINE_SET_FOLDER', `sets.${set} is '${path}', expected a path inside '${folder}'`)
    }
  }
  return definition
}

/** Types a dataset definition. Returns its argument unchanged. */
export function defineDataset<Output>(definition: DatasetDefinition<Output>): DatasetDefinition<Output> {
  return definition
}

/** Feature row builders. */
export const features = {
  tokens(_options: { readonly max: number; readonly rows: readonly FeatureRow[] }): TokensInput {
    throw new Error('not implemented: K1')
  },
  shape(): FeatureRow {
    throw new Error('not implemented: K1')
  },
  hash(_options: { readonly buckets: number; readonly k: number }): FeatureRow {
    throw new Error('not implemented: K1')
  },
  flag(_name: string): FeatureRow {
    throw new Error('not implemented: K1')
  },
}

/** Layer builders for the closed catalog. */
export const layers = {
  embed(_size: number): EmbedLayer {
    throw new Error('not implemented: K1')
  },
  conv(_options: { readonly taps: number }): ConvLayer {
    throw new Error('not implemented: K1')
  },
  biScan(_size: number): BiScanLayer {
    throw new Error('not implemented: K1')
  },
  dense(_size: number, _activation: Activation): DenseLayer {
    throw new Error('not implemented: K1')
  },
}

/** int6 quantization-aware training from `qatFrom` (a share of the run) on. */
export function int6(_options: { readonly qatFrom: number }): Int6Quantization {
  throw new Error('not implemented: K1')
}

/** Marks the test set. Only `promote` reads it. */
export function sealed(_path: string): SealedSet {
  throw new Error('not implemented: K1')
}
