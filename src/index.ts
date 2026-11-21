// Public types from SPEC.md. Only the types and the two define functions exist so far.

/** One feature row computed for every token by the shared featurizer. */
export type FeatureRow =
  | { readonly kind: 'shape' }
  | { readonly kind: 'hash'; readonly buckets: number; readonly k: number }
  | { readonly kind: 'flag'; readonly name: string }

/** Token input: the text is split into at most `max` tokens, each with the given feature rows. */
export interface TokensInput {
  readonly kind: 'tokens'
  readonly max: number
  readonly rows: readonly FeatureRow[]
}

/** The closed layer catalog of the first version. */
export type LayerKind = 'embed' | 'conv' | 'biScan' | 'dense'

export type Activation = 'relu' | 'tanh' | 'none'

export interface EmbedLayer {
  readonly kind: 'embed'
  readonly size: number
}

export interface ConvLayer {
  readonly kind: 'conv'
  readonly taps: number
}

export interface BiScanLayer {
  readonly kind: 'biScan'
  readonly size: number
}

export interface DenseLayer {
  readonly kind: 'dense'
  readonly size: number
  readonly activation: Activation
}

export type Layer = EmbedLayer | ConvLayer | BiScanLayer | DenseLayer

/** `retrieve` is planned; only `tag` and `pooled` have a definition in the first version. */
export type HeadKind = 'tag' | 'pooled' | 'retrieve'

/** A label for every token. */
export interface TagHead<Labels extends readonly string[] = readonly string[]> {
  readonly kind: 'tag'
  readonly labels: Labels
}

/** One class for the whole input. */
export interface PooledClassHead<Labels extends readonly string[] = readonly string[]> {
  readonly kind: 'pooled'
  readonly labels: Labels
}

/** A fixed number of values for the whole input. */
export interface PooledValuesHead {
  readonly kind: 'pooled'
  readonly outputs: number
}

export type Head = TagHead | PooledClassHead | PooledValuesHead

/** int6 quantization-aware training, starting at `qatFrom` (a share of the run, 0 to 1). */
export interface Int6Quantization {
  readonly kind: 'int6'
  readonly qatFrom: number
}

export interface Budgets {
  readonly brotliBytes: number
  readonly macsPerToken: number
}

export interface ModelDefinition {
  readonly name: string
  readonly input: TokensInput
  readonly net: readonly Layer[]
  readonly head: Head
  readonly quant?: Int6Quantization
  readonly budgets: Budgets
}

/** The raw output a head produces, inferred from the definition: labels type the result. */
export type HeadOutput<H extends Head> =
  H extends TagHead<infer Labels>
    ? Labels[number][]
    : H extends PooledClassHead<infer Labels>
      ? Labels[number]
      : number[]

export type ModelOutput<D extends ModelDefinition> = HeadOutput<D['head']>

/** A test set that only `promote` may read. */
export interface SealedSet {
  readonly kind: 'sealed'
  readonly path: string
}

export interface EvalSets {
  readonly train: string
  readonly dev: string
  readonly test: SealedSet
}

export interface EvalGate {
  readonly floors: 'promoted'
  readonly noise: number
}

export interface EvalDefinition<Output = unknown, Input = string> {
  readonly sets: EvalSets
  readonly metric: (pred: Output, gold: Output) => number
  readonly baselines?: Readonly<Record<string, (input: Input) => Output>>
  readonly gate: EvalGate
}

export type Backend = 'webgpu' | 'cpu'

export type BackendRequest = 'auto' | Backend

/** A run-time failure, named `<PREFIX>_<WHAT_FAILED>`, with why it happened and how to fix it. */
export interface RunError {
  readonly code: string
  readonly why: string
  readonly fix: string
}

/** Run-time results never throw: `[error, undefined]` or `[undefined, data]`. */
export type RunResult<Data> = readonly [error: RunError, data: undefined] | readonly [error: undefined, data: Data]

/** What `inspect()` reports about the last run. */
export interface Inspection {
  readonly backend: Backend
  readonly reason: string
  readonly bytes: number
  readonly macs: number
}

/** Types a model definition. Returns its argument unchanged. */
export function defineModel<const D extends ModelDefinition>(definition: D): D {
  return definition
}

/** Types an evaluation definition. Returns its argument unchanged. */
export function defineEval<Output, Input = string>(
  definition: EvalDefinition<Output, Input>,
): EvalDefinition<Output, Input> {
  return definition
}
