// defineModel, defineEval, defineDataset and the builders. Builders: K1. Model validation: K2.

import { evalError, type EvalCode } from './runtime-errors.ts'
import { BROTLI_BUDGET_FACTOR, budgetFloorBytes, plan } from './kit/plan.ts'
import type {
  Activation,
  BiScanLayer,
  Budgets,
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
  ModelPlan,
  PooledClassHead,
  PooledValuesHead,
  RetrieveHead,
  SealedSet,
  ShapeRow,
  TagHead,
  TokensInput,
  TrainOptions,
} from './types.ts'

/**
 * Throws `DEFINE_BUDGET_INVALID` when a budget is not a positive integer, then `DEFINE_BUDGET_EXCEEDED` when the plan
 * already exceeds a budget before any training.
 */
function checkBudgets(modelPlan: ModelPlan, budgets: Budgets): void {
  const record: Partial<Record<keyof Budgets, unknown>> = isRecord(budgets) ? budgets : {}
  for (const key of ['brotliBytes', 'macsPerToken'] as const) {
    const value = record[key]
    if (!isPositiveInteger(value)) {
      const text = typeof value === 'string' ? `'${value}'` : String(value)
      throw evalError('DEFINE_BUDGET_INVALID', `budgets.${key} is ${text}, expected a positive integer`)
    }
  }
  if (modelPlan.macsPerToken > budgets.macsPerToken) {
    throw evalError(
      'DEFINE_BUDGET_EXCEEDED',
      `the layers need ${modelPlan.macsPerToken} multiply-adds per token, budgets.macsPerToken is ${budgets.macsPerToken}`,
    )
  }
  const floor = budgetFloorBytes(modelPlan)
  if (floor > BROTLI_BUDGET_FACTOR * budgets.brotliBytes) {
    throw evalError(
      'DEFINE_BUDGET_EXCEEDED',
      `the tensors after the embedding table pack to ${floor} int6 bytes, more than ${BROTLI_BUDGET_FACTOR} times budgets.brotliBytes (${budgets.brotliBytes}), and Brotli shrinks packed int6 to no less than about 0.57 of its size`,
    )
  }
}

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

/** The value as text for a message: strings quoted, everything else as `String` writes it. */
function shown(value: unknown): string {
  if (typeof value === 'string') return `'${value}'`
  if (Array.isArray(value)) return `[${value.map(shown).join(', ')}]`
  return typeof value === 'object' && value !== null ? 'an object' : String(value)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Throws `code` with `message`. */
function invalid(code: EvalCode, message: string): never {
  throw evalError(code, message)
}

const isPositiveInteger = (value: unknown): value is number =>
  typeof value === 'number' && Number.isInteger(value) && value > 0
const isPositiveFinite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0
const isNonNegativeFinite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0

/**
 * Throws `DEFINE_TRAIN_INVALID` naming the first option that cannot train. The trainer calls it too, so `train()` fails
 * with the same code as `defineEval`. `negatives` is checked when present; `requireNegatives` (a retrieve head) also
 * requires it.
 */
export function checkTrain(train: unknown, requireNegatives = false): asserts train is TrainOptions {
  if (!isRecord(train))
    return invalid('DEFINE_TRAIN_INVALID', `train is ${shown(train)}, expected the training options`)
  const { seeds, epochs, batch, learningRate, warmup, budgetSeconds, negatives } = train
  if (!Array.isArray(seeds) || seeds.length === 0)
    invalid('DEFINE_TRAIN_INVALID', `train.seeds is ${shown(seeds)}, expected at least one seed`)
  const list: readonly unknown[] = Array.isArray(seeds) ? seeds : []
  for (const [index, seed] of list.entries()) {
    if (!Number.isSafeInteger(seed))
      invalid('DEFINE_TRAIN_INVALID', `train.seeds[${index}] is ${shown(seed)}, expected an integer`)
    if (list.indexOf(seed) !== index)
      invalid('DEFINE_TRAIN_INVALID', `train.seeds[${index}] repeats seed ${shown(seed)}`)
  }
  if (!isPositiveInteger(epochs))
    invalid('DEFINE_TRAIN_INVALID', `train.epochs is ${shown(epochs)}, expected a positive integer`)
  if (!isPositiveInteger(batch))
    invalid('DEFINE_TRAIN_INVALID', `train.batch is ${shown(batch)}, expected a positive integer`)
  if (!isPositiveFinite(learningRate)) {
    invalid('DEFINE_TRAIN_INVALID', `train.learningRate is ${shown(learningRate)}, expected a finite number above 0`)
  }
  if (!isNonNegativeFinite(warmup) || warmup >= 1) {
    invalid(
      'DEFINE_TRAIN_INVALID',
      `train.warmup is ${shown(warmup)}, expected a number from 0 up to, not including, 1`,
    )
  }
  if (!isPositiveFinite(budgetSeconds)) {
    invalid('DEFINE_TRAIN_INVALID', `train.budgetSeconds is ${shown(budgetSeconds)}, expected a finite number above 0`)
  }
  if (negatives === undefined ? requireNegatives : !isPositiveInteger(negatives)) {
    invalid(
      'DEFINE_TRAIN_INVALID',
      `train.negatives is ${shown(negatives)}, expected a positive integer${requireNegatives ? ' (a retrieve head needs it)' : ''}`,
    )
  }
}

function checkData(data: unknown): void {
  if (!isRecord(data))
    return invalid('DEFINE_DATA_INVALID', `data is ${shown(data)}, expected defineDataset({ seed, minSize })`)
  if (!Number.isSafeInteger(data.seed))
    invalid('DEFINE_DATA_INVALID', `data.seed is ${shown(data.seed)}, expected an integer`)
  const { minSize, generate } = data
  for (const set of ['train', 'dev', 'test'] as const) {
    const count = isRecord(minSize) ? minSize[set] : undefined
    if (!isPositiveInteger(count))
      invalid('DEFINE_DATA_INVALID', `data.minSize.${set} is ${shown(count)}, expected a positive integer`)
  }
  if (generate === undefined) return
  if (!isRecord(generate))
    return invalid('DEFINE_DATA_INVALID', `data.generate is ${shown(generate)}, expected an object of generators`)
  for (const [set, generator] of Object.entries(generate)) {
    if (!['train', 'dev', 'test'].includes(set))
      invalid('DEFINE_DATA_INVALID', `data.generate.${set} is not a set name`)
    if (generator !== undefined && typeof generator !== 'function') {
      invalid('DEFINE_DATA_INVALID', `data.generate.${set} is ${shown(generator)}, expected a function`)
    }
  }
}

function checkGate(gate: unknown): void {
  if (!isRecord(gate) || gate.floors !== 'promoted') {
    const floors = isRecord(gate) ? gate.floors : gate
    throw evalError('DEFINE_GATE_INVALID', `gate.floors is ${shown(floors)}, expected 'promoted'`)
  }
  if (!isNonNegativeFinite(gate.noise)) {
    throw evalError('DEFINE_GATE_INVALID', `gate.noise is ${shown(gate.noise)}, expected a finite number of at least 0`)
  }
}

function checkParity(parity: unknown): void {
  if (!isRecord(parity)) {
    throw evalError('DEFINE_PARITY_INVALID', `parity is ${shown(parity)}, expected { tolerance }`)
  }
  const { tolerance } = parity
  if (!isNonNegativeFinite(tolerance)) {
    throw evalError(
      'DEFINE_PARITY_INVALID',
      `parity.tolerance is ${shown(tolerance)}, expected a finite number of at least 0`,
    )
  }
}

function checkShip(ship: unknown): void {
  if (ship === undefined) return
  if (!isRecord(ship) || !isPositiveInteger(ship.brotliBytes)) {
    const value = isRecord(ship) ? ship.brotliBytes : ship
    throw evalError('DEFINE_SHIP_INVALID', `ship.brotliBytes is ${shown(value)}, expected a positive integer`)
  }
  const { files } = ship
  if (!Array.isArray(files) || files.length === 0 || !files.every((file) => typeof file === 'string' && file !== '')) {
    throw evalError('DEFINE_SHIP_INVALID', `ship.files is ${shown(files)}, expected a non-empty list of paths`)
  }
}

function checkFunctions(metric: unknown, decode: unknown, baselines: unknown): void {
  if (typeof metric !== 'function') {
    throw evalError('DEFINE_EVAL_INVALID', `metric is ${shown(metric)}, expected a function`)
  }
  if (decode !== undefined && typeof decode !== 'function') {
    throw evalError('DEFINE_EVAL_INVALID', `decode is ${shown(decode)}, expected a function`)
  }
  if (!isRecord(baselines)) {
    throw evalError('DEFINE_EVAL_INVALID', `baselines is ${shown(baselines)}, expected an object of functions`)
  }
  for (const [name, baseline] of Object.entries(baselines)) {
    if (typeof baseline !== 'function') {
      throw evalError('DEFINE_EVAL_INVALID', `baselines.${name} is ${shown(baseline)}, expected a function`)
    }
  }
}

/**
 * Types an evaluation definition from its model and checks it with `checkEval`. `model` is the model file's default
 * export: it types `decode`'s head output and the input of `decode` and the baselines. With `decode`, its return type
 * types `metric`, the baselines and the generators; without it, or with one that returns the head output, the head
 * output does. Returns `definition` unchanged.
 */
export function defineEval<const D extends ModelDefinition, Output>(
  model: D,
  definition: EvalDefinition<Output, EvalInput<D>, ModelOutput<D>> & {
    readonly decode: (raw: ModelOutput<D>, input: EvalInput<D>) => Output
  },
): EvalDefinition<Output, EvalInput<D>, ModelOutput<D>>
export function defineEval<const D extends ModelDefinition>(
  model: D,
  definition: EvalDefinition<ModelOutput<D>, EvalInput<D>, ModelOutput<D>>,
): EvalDefinition<ModelOutput<D>, EvalInput<D>, ModelOutput<D>>
export function defineEval<const D extends ModelDefinition, Output>(
  model: D,
  definition: EvalDefinition<Output, EvalInput<D>, ModelOutput<D>>,
): EvalDefinition<Output, EvalInput<D>, ModelOutput<D>> {
  checkEval(model, definition)
  return definition
}

/**
 * Checks an evaluation definition against its model: the set folders (`DEFINE_SET_FOLDER`), then every option
 * (`DEFINE_DATA_INVALID`, `DEFINE_TRAIN_INVALID`, `DEFINE_GATE_INVALID`, `DEFINE_PARITY_INVALID`,
 * `DEFINE_SHIP_INVALID`, `DEFINE_EVAL_INVALID`); a retrieve model's `train` needs `negatives`. Only the set paths and
 * the table are typed: an eval file is plain TypeScript that may skip the types, so every option is checked as a value.
 */
export function checkEval(model: ModelDefinition, definition: Pick<EvalDefinition, 'sets' | 'table'>): void {
  // The form before the model came first, `defineEval({ ... })`, passes the eval as `model` and nothing after it.
  if (typeof model !== 'object' || model === null || !('head' in model) || !('input' in model)) {
    throw evalError('DEFINE_EVAL_MODEL', 'the first argument of defineEval is not a model definition')
  }
  if (typeof definition !== 'object' || definition === null) {
    throw evalError('DEFINE_EVAL_MODEL', 'defineEval has no eval definition after the model')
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
      throw evalError(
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
      throw evalError(
        'DEFINE_SET_FOLDER',
        `table is '${table}', expected a relative path inside the package and outside the set folders`,
      )
    }
  }
  const options: Partial<Record<keyof EvalDefinition, unknown>> = definition
  checkData(options.data)
  checkTrain(options.train, model.head.kind === 'retrieve')
  checkGate(options.gate)
  checkParity(options.parity)
  checkShip(options.ship)
  checkFunctions(options.metric, options.decode, options.baselines)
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
