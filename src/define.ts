// defineModel, defineEval, defineDataset and the builders. Builders: K1. Model validation: K2.

import { engineError } from './runtime-errors.ts'
import { checkBudgets, plan } from './kit/plan.ts'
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

/**
 * Types a model definition and checks it. Returns its argument unchanged. Throws `DEFINE_NET_ORDER`,
 * `DEFINE_LAYER_SHAPE`, `DEFINE_HEAD_LABELS` or `DEFINE_BUDGET_EXCEEDED` with a fix.
 */
export function defineModel<const D extends ModelDefinition>(definition: D): D {
  checkBudgets(plan(definition), definition.budgets)
  return definition
}

/**
 * A relative path in POSIX normal form: `.` and empty segments dropped, `..` folded into its parent. A `..` that
 * leaves the start is kept. The runtime imports no `node:` module, so this is `path.posix.normalize` without it.
 */
function normalize(path: string): string {
  const segments: string[] = []
  for (const segment of path.split('/')) {
    if (segment === '' || segment === '.') continue
    if (segment === '..' && segments.length > 0 && segments.at(-1) !== '..') segments.pop()
    else segments.push(segment)
  }
  return segments.join('/')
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
    // A set path must already be in normal form, so the folder its text names is the folder it reads.
    if (typeof path !== 'string' || !path.startsWith(folder) || normalize(path) !== path) {
      throw engineError(
        'DEFINE_SET_FOLDER',
        `sets.${set} is '${path}', expected a path inside '${folder}' without '.', '..' or empty segments`,
      )
    }
  }
  // A retrieve table is an input, not a split, so it lives inside the package and outside the three set folders.
  const { table } = definition
  if (table !== undefined) {
    const normal = normalize(table)
    if (
      table.startsWith('/') ||
      normal === '..' ||
      normal.startsWith('../') ||
      folders.some(([, , folder]) => `${normal}/`.startsWith(folder))
    ) {
      throw engineError(
        'DEFINE_SET_FOLDER',
        `table is '${table}', expected a relative path inside the package and outside the set folders`,
      )
    }
  }
  return definition
}

/** Types a dataset definition. Returns its argument unchanged. */
export function defineDataset<Output>(definition: DatasetDefinition<Output>): DatasetDefinition<Output> {
  return definition
}

/** Feature row builders. They return plain objects; `rowLayout` checks them (`DEFINE_FEATURE_ROW`). */
export const features = {
  /** Token input: at most `max` tokens, each with the given feature rows. */
  tokens(options: { readonly max: number; readonly rows: readonly FeatureRow[] }): TokensInput {
    return { kind: 'tokens', max: options.max, rows: options.rows }
  },
  /** Character class and length bucket: 2 slots over 13 embedding rows. */
  shape(): FeatureRow {
    return { kind: 'shape' }
  },
  /** `k` distinct FNV-1a rows of the lowercased token among `buckets` embedding rows. */
  hash(options: { readonly buckets: number; readonly k: number }): FeatureRow {
    return { kind: 'hash', buckets: options.buckets, k: options.k }
  },
  /** One embedding row, on for a token when the caller's flag `name` is true for it. */
  flag(name: string): FeatureRow {
    return { kind: 'flag', name }
  },
}

/** Layer builders for the closed catalog. */
export const layers = {
  embed(size: number): EmbedLayer {
    return { kind: 'embed', size }
  },
  conv(options: { readonly taps: number }): ConvLayer {
    return { kind: 'conv', taps: options.taps }
  },
  biScan(size: number): BiScanLayer {
    return { kind: 'biScan', size }
  },
  dense(size: number, activation: Activation): DenseLayer {
    return { kind: 'dense', size, activation }
  },
}

/** int6 quantization-aware training from `qatFrom` (a share of the run) on. */
export function int6(options: { readonly qatFrom: number }): Int6Quantization {
  return { kind: 'int6', qatFrom: options.qatFrom }
}

/** Marks the test set. Only `promote` reads it. */
export function sealed(path: string): SealedSet {
  return { kind: 'sealed', path }
}
