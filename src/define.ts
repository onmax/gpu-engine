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
  EvalInput,
  FeatureRow,
  FlagRow,
  HashRow,
  Int6Quantization,
  ModelDefinition,
  ModelOutput,
  PooledClassHead,
  PooledValuesHead,
  RetrieveHead,
  SealedSet,
  ShapeRow,
  TagHead,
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

/**
 * Types an evaluation definition from its model and checks its set folders. `model` is the model file's default
 * export: it types `decode`'s head output and the input of `decode` and the baselines, and `decode`'s return type
 * (the head output without `decode`) types `metric` and the baselines. Returns `definition` unchanged.
 */
export function defineEval<const D extends ModelDefinition, Output = ModelOutput<D>>(
  model: D,
  definition: EvalDefinition<Output, EvalInput<D>, ModelOutput<D>>,
): EvalDefinition<Output, EvalInput<D>, ModelOutput<D>> {
  // The form before the model came first, `defineEval({ ... })`, passes the eval as `model` and nothing after it.
  if (typeof model !== 'object' || model === null || !('head' in model) || !('input' in model)) {
    throw engineError('DEFINE_EVAL_MODEL', 'the first argument of defineEval is not a model definition')
  }
  if (typeof definition !== 'object' || definition === null) {
    throw engineError('DEFINE_EVAL_MODEL', 'defineEval has no eval definition after the model')
  }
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

// Builders (SPEC.md section 11): one options object each, keyed by the fields of the part they return. Each copies
// only the fields it names, in definition order, and checks nothing: `defineModel` checks the whole definition.

/** Feature row builders. `rowLayout` checks what they return (`DEFINE_FEATURE_ROW`). */
export const features = {
  /** Token input: at most `max` tokens, each with the given feature rows. Keeps the rows' types, flag names included. */
  tokens<const Rows extends readonly FeatureRow[]>(options: {
    readonly max: number
    readonly rows: Rows
  }): TokensInput<Rows> {
    return { kind: 'tokens', max: options.max, rows: options.rows }
  },
  /** Character class and length bucket: 2 slots over 13 embedding rows. */
  shape(): ShapeRow {
    return { kind: 'shape' }
  },
  /** `k` distinct FNV-1a rows of the lowercased token among `buckets` embedding rows. */
  hash(options: { readonly buckets: number; readonly k: number }): HashRow {
    return { kind: 'hash', buckets: options.buckets, k: options.k }
  },
  /** One embedding row, on for a token when the caller's flag `name` is true for it. */
  flag<const Name extends string>(options: { readonly name: Name }): FlagRow<Name> {
    return { kind: 'flag', name: options.name }
  },
}

/** Layer builders for the closed catalog. */
export const layers = {
  /** Sums each token's feature rows into `size` values. The first layer, once. */
  embed(options: { readonly size: number }): EmbedLayer {
    return { kind: 'embed', size: options.size }
  },
  /** Mixes each token with its neighbours over `taps` (odd) positions, one kernel per channel. */
  conv(options: { readonly taps: number }): ConvLayer {
    return { kind: 'conv', taps: options.taps }
  },
  /** A gated scan of `size` channels in each direction; writes `2 * size` values per token. */
  biScan(options: { readonly size: number }): BiScanLayer {
    return { kind: 'biScan', size: options.size }
  },
  /** A fully connected layer of `size` values with an activation. */
  dense(options: { readonly size: number; readonly activation: Activation }): DenseLayer {
    return { kind: 'dense', size: options.size, activation: options.activation }
  },
}

/** What `heads.pooled` returns before `defineModel` checks that exactly one of `labels` and `outputs` is set. */
interface PooledFields {
  readonly kind: 'pooled'
  readonly labels?: readonly string[]
  readonly outputs?: number
}

function pooled<const Labels extends readonly string[]>(options: {
  readonly labels: Labels
  readonly outputs?: never
}): PooledClassHead<Labels>
function pooled(options: { readonly outputs: number; readonly labels?: never }): PooledValuesHead
function pooled(options: { readonly labels?: readonly string[]; readonly outputs?: number }): PooledFields {
  // Both or neither form reaches `defineModel`, which names the mistake (`DEFINE_HEAD_LABELS`).
  const { labels, outputs } = options
  return {
    kind: 'pooled',
    ...(labels === undefined ? {} : { labels }),
    ...(outputs === undefined ? {} : { outputs }),
  }
}

/** Head builders, one per head kind. Labels keep their literal types, so they type the result. */
export const heads = {
  /** A label for every token. */
  tag<const Labels extends readonly string[]>(options: { readonly labels: Labels }): TagHead<Labels> {
    return { kind: 'tag', labels: options.labels }
  },
  /** One answer for the whole input: one of `labels`, or `outputs` numbers. */
  pooled,
  /** Scores the input against each table row through one shared tower of `size` values. */
  retrieve(options: { readonly size: number }): RetrieveHead {
    return { kind: 'retrieve', size: options.size }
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
