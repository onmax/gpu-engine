// Every public and shared type. SPEC.md is the source of truth; units append here when they add a shared shape.

import type { DiagnosticCode } from './errors.ts'
import type { RunCode } from './runtime-errors.ts'

// ---------------------------------------------------------------------------
// Model definition (SPEC.md sections 4, 5, 11)

/** Character class and length bucket of a token. */
export interface ShapeRow {
  readonly kind: 'shape'
}

/** `k` distinct hashed rows of the lowercased token among `buckets` embedding rows. */
export interface HashRow {
  readonly kind: 'hash'
  readonly buckets: number
  readonly k: number
}

/** One embedding row, on for a token when the caller's flag `name` is true for it. */
export interface FlagRow<Name extends string = string> {
  readonly kind: 'flag'
  readonly name: Name
}

/** One feature row computed for every token by the shared featurizer. */
export type FeatureRow = ShapeRow | HashRow | FlagRow

/** Token input: the text is split into at most `max` tokens, each with the given feature rows. */
export interface TokensInput<Rows extends readonly FeatureRow[] = readonly FeatureRow[]> {
  readonly kind: 'tokens'
  readonly max: number
  readonly rows: Rows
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

/** One score for the input against each row of a table, through one shared tower. */
export interface RetrieveHead {
  readonly kind: 'retrieve'
  readonly size: number
}

export type Head = TagHead | PooledClassHead | PooledValuesHead | RetrieveHead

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

/** The part of a definition the weights file carries and hashes. Budgets are not part of it. */
export type CanonicalDefinition = Omit<ModelDefinition, 'budgets'>

/** One table row in a retrieve head's ranking. */
export interface RetrieveMatch<Id extends string = string> {
  readonly id: Id
  readonly score: number
}

/**
 * The raw output a head produces, inferred from the definition: labels type the result. A retrieve head ranks every
 * table row, highest score first; the table's ids type `id`.
 */
export type HeadOutput<H extends Head, Id extends string = string> =
  H extends TagHead<infer Labels>
    ? Labels[number][]
    : H extends PooledClassHead<infer Labels>
      ? Labels[number]
      : H extends RetrieveHead
        ? RetrieveMatch<Id>[]
        : number[]

export type ModelOutput<D extends ModelDefinition, Id extends string = string> = HeadOutput<D['head'], Id>

// ---------------------------------------------------------------------------
// Featurizer (plan 3.2, owned by K1)

/** What a model runs on: text, or text with one boolean per token for each declared flag. */
export type ModelInput =
  | string
  | { readonly text: string; readonly flags?: Readonly<Record<string, readonly boolean[]>> }

/** The names of the flag rows a definition declares; `never` when it declares none. */
export type FlagNames<D extends ModelDefinition> = Extract<D['input']['rows'][number], FlagRow>['name']

/**
 * The input an eval's `decode` and baselines receive for model `D`: the text for a model without flag rows, else the
 * input as the data row holds it, text or `{ text, flags? }` with the declared flag names (SPEC.md section 11). A
 * definition whose flag names are not known (`string`) gets `ModelInput`.
 */
export type EvalInput<D extends ModelDefinition = ModelDefinition> = [FlagNames<D>] extends [never]
  ? string
  : string extends FlagNames<D>
    ? ModelInput
    : string | { readonly text: string; readonly flags?: Readonly<Partial<Record<FlagNames<D>, readonly boolean[]>>> }

export interface Token {
  readonly text: string
  readonly start: number
  readonly end: number
}

/** The block of embedding rows and slots one feature row owns. */
export interface FeatureBlock {
  readonly feature: FeatureRow
  /** First embedding row of this block. */
  readonly row: number
  readonly rows: number
  /** First slot of this block in a token's slot list. */
  readonly slot: number
  readonly slots: number
}

export interface RowLayout {
  /** Slots per token. */
  readonly slots: number
  /** Embedding rows in total. */
  readonly rows: number
  readonly blocks: readonly FeatureBlock[]
}

/** Featurizer output: `rows[t * slots + s]` is an embedding row index, `-1` for an empty slot. */
export interface FeatureRows {
  readonly count: number
  readonly slots: number
  readonly rows: Int32Array
}

/** A seeded source of uniform numbers in [0, 1). */
export type Random = () => number

// ---------------------------------------------------------------------------
// Plan and ops (plan 3.3, K2 and K3; contracts in src/kit/ops.ts)

/** Everything one op can be planned from: a layer or a head. */
export type OpSpec = Layer | Head

export type OpKind = OpSpec['kind']

/** A tensor shape an op asks for, before the plan places it. */
export interface TensorShape {
  readonly name: string
  readonly shape: readonly number[]
}

/** A tensor placed in the one `Float32Array` of all parameters. */
export interface TensorSpec extends TensorShape {
  readonly offset: number
  readonly length: number
}

export interface OpPlan<S extends OpSpec = OpSpec> {
  readonly index: number
  readonly spec: S
  readonly inWidth: number
  readonly outWidth: number
  readonly tensors: readonly TensorSpec[]
  /** Multiply-adds per token. */
  readonly macs: number
}

export interface ModelPlan {
  readonly definition: CanonicalDefinition
  readonly layout: RowLayout
  /** Net layers in order, then the head's op. */
  readonly ops: readonly OpPlan[]
  /** Parameter count: the length of the weights array. */
  readonly size: number
  readonly macsPerToken: number
  readonly slots: number
  readonly rows: number
  readonly maxTokens: number
  /** Width of the logits per token (per input for pooled and retrieve heads). */
  readonly outWidth: number
  /** Definition hash, as written in the weights file header. */
  readonly hash: string
}

// ---------------------------------------------------------------------------
// Weights format (plan 3.4, K2)

/** One tensor as stored: int6 levels (-31..31) with a scale, or raw float32 values. */
export interface EncodedTensor {
  readonly name: string
  readonly shape: readonly number[]
  readonly bitWidth: 6 | 32
  readonly scale: number
  readonly values: Int8Array | Float32Array
}

/** A decoded weights file. `encode(decode(bytes))` is byte-identical. */
export interface WeightsFile {
  readonly version: number
  readonly hash: string
  readonly definition: CanonicalDefinition
  readonly tensors: readonly EncodedTensor[]
}

// ---------------------------------------------------------------------------
// Evaluation and data (plan 3.8, 3.9; SPEC.md sections 6, 7, 11)

/** A test set that only `promote` may read. */
export interface SealedSet {
  readonly kind: 'sealed'
  readonly path: string
}

export type SetKind = 'train' | 'dev' | 'test'

export interface EvalSets {
  readonly train: string
  readonly dev: string
  readonly test: SealedSet
}

/** Gold in the shape of the head: tags per token, one label, values, or table row ids. */
export type Gold = readonly string[] | string | readonly number[]

/** One data row. Scores compare against `expect` when present, else against `decode(gold)`. */
export interface Example<Output = unknown> {
  readonly input: ModelInput
  readonly gold: Gold
  readonly expect?: Output
  readonly group?: string
  /** Words no two sets may share (`DATA_VOCAB_SHARED`), such as the unit words when the test units must be unseen. */
  readonly vocab?: readonly string[]
}

/** Generates the examples of one set from a seeded random source. */
export type DatasetGenerator<Output = unknown> = (random: Random) => readonly Example<Output>[]

export interface DatasetDefinition<Output = unknown> {
  readonly seed: number
  readonly minSize: Readonly<Record<SetKind, number>>
  /** A generator per set, each optional. At level 3 there is no `test` generator (SPEC.md section 7, Level 3). */
  readonly generate?: Readonly<Partial<Record<SetKind, DatasetGenerator<Output>>>>
}

export interface TrainOptions {
  readonly seeds: readonly number[]
  readonly epochs: number
  readonly batch: number
  readonly learningRate: number
  /** Share of the planned steps spent on linear warm-up, 0 to 1. */
  readonly warmup: number
  /** Wall-clock budget for all seeds together. */
  readonly budgetSeconds: number
  /** Retrieve heads only, and required there: other table rows each example trains against, drawn per step. */
  readonly negatives?: number
}

export interface EvalGate {
  readonly floors: 'promoted'
  readonly noise: number
}

export interface ParityOptions {
  /** Largest allowed absolute logit difference between CPU and WGSL. */
  readonly tolerance: number
}

export interface ShipOptions {
  readonly brotliBytes: number
  readonly files: readonly string[]
}

/**
 * An eval definition. `defineEval(model, ...)` fills the type parameters from the model: `Output` is the result type,
 * `Input` is `EvalInput<typeof model>`, `Raw` is `ModelOutput<typeof model>`.
 */
export interface EvalDefinition<Output = unknown, Input = ModelInput, Raw = unknown> {
  readonly sets: EvalSets
  readonly data: DatasetDefinition<Output>
  readonly train: TrainOptions
  readonly metric: (pred: Output, gold: Output) => number
  /** Turns the head output (or gold in the same shape) into the typed result. */
  readonly decode?: (raw: Raw, input: Input) => Output
  readonly baselines: Readonly<Record<string, (input: Input) => Output>>
  readonly gate: EvalGate
  readonly parity: ParityOptions
  readonly ship?: ShipOptions
  /** Table rows for a retrieve head, `{ id, text }` per line. An input, not a split. */
  readonly table?: string
}

/** A loaded model package: the folder, its two files and their default exports. */
export interface Project {
  readonly dir: string
  readonly modelFile: string
  readonly evalFile: string
  readonly model: ModelDefinition
  readonly evaluation: EvalDefinition
  /**
   * A retrieve head's table rows from `evaluation.table`, the rows that parse; `undefined` for other heads or when the
   * file is missing. The data step reports what is wrong with the file.
   */
  readonly table?: readonly TableRow[]
}

// ---------------------------------------------------------------------------
// Training (plan 3.11, T1)

/** The weights a dev scorer judges: quantized when the definition has `quant`, so float scores are never reported. */
export interface ScoredModel {
  readonly plan: ModelPlan
  readonly weights: Float32Array
}

/**
 * Scores weights on dev; higher is better. `train` calls it at every epoch end and picks checkpoints by it. The default
 * is minus the mean dev loss of the quantized weights.
 */
export type DevScorer = (model: ScoredModel) => number | Promise<number>

/** Weights at one point of a run, with their dev score. Quantized when the definition has `quant`. */
export interface TrainCheckpoint {
  readonly weights: Float32Array
  readonly dev: number
  /** Optimizer steps taken when the checkpoint was scored. */
  readonly step: number
  /** Epochs completed when the checkpoint was scored. */
  readonly epoch: number
}

/** One seed's run. `best` is never worse than `last` on dev. */
export interface SeedRun {
  readonly seed: number
  readonly best: TrainCheckpoint
  readonly last: TrainCheckpoint
  readonly steps: number
  readonly seconds: number
  readonly stoppedBy: 'epochs' | 'budget'
  /** The first step whose summed batch loss was not finite, when the run diverged. */
  readonly divergedAt?: number
}

export interface TrainResult {
  readonly plan: ModelPlan
  /** The chosen checkpoint: the best one of the seed with the best dev score, quantized when the definition has `quant`. */
  readonly weights: Float32Array
  readonly seed: number
  /** `last` when the chosen checkpoint is the run's final weights, else `best`. */
  readonly checkpoint: 'best' | 'last'
  /** Steps of the chosen seed's run. */
  readonly steps: number
  /** Wall-clock seconds for all seeds. */
  readonly seconds: number
  /** `budget` when any seed stopped on the wall-clock budget. */
  readonly stoppedBy: 'epochs' | 'budget'
  /** Best dev score per seed, on quantized weights, keyed by the seed. The harness reports their spread. */
  readonly devBySeed: Readonly<Record<string, number>>
  /** Every seed's run in `options.seeds` order, with its best and last checkpoints. Nothing is written to disk. */
  readonly runs: readonly SeedRun[]
}

// ---------------------------------------------------------------------------
// Runtime (plan 3.5, SPEC.md section 9)

export type Backend = 'webgpu' | 'cpu'

export type BackendRequest = 'auto' | Backend

/** A diagnostic: a code with why and fix, and a message that names files and counts, never examples. */
export interface Diagnostic {
  readonly code: DiagnosticCode
  readonly message: string
  readonly why: string
  readonly fix: string
  readonly file?: string
  readonly line?: number
}

/** A run-time failure: a load error or a run error, always with a run code (`WEIGHTS_*` or `RUN_*`). */
export interface RunError extends Diagnostic {
  readonly code: RunCode
}

/** Run-time results never throw: `[error, undefined]` or `[undefined, data]`. */
export type RunResult<Data> = readonly [error: RunError, data: undefined] | readonly [error: undefined, data: Data]

/** What `inspect()` reports about the last run. */
export interface Inspection {
  readonly backend: Backend
  readonly reason: string
  readonly bytes: number
  readonly macs: number
  readonly inputMax?: number
  /** The loaded definition's head kind. Absent when loading failed. */
  readonly head?: Head['kind']
}

/** Which backend would run, before anything loads. */
export interface Availability {
  readonly backend: Backend
  readonly reason: string
}

/** One row a retrieve head scores against. */
export interface TableRow<Id extends string = string> {
  readonly id: Id
  readonly text: string
}

/**
 * A WebGPU entry point: `navigator.gpu`, or `create([])` from the `webgpu` package in Node. Typed by the one method
 * the runtime calls, so these declarations need no WebGPU or DOM types.
 */
export interface GpuEntryPoint {
  requestAdapter(): Promise<object | null>
}

/**
 * A `GPUDevice` the caller opened and owns, for sharing one device with the rest of the app. Typed by two members
 * every device has, so these declarations need no WebGPU or DOM types.
 */
export interface GpuDevice {
  readonly queue: object
  readonly lost: Promise<object>
}

export interface LoadOptions<D extends ModelDefinition = ModelDefinition, Id extends string = string> {
  readonly backend: BackendRequest
  /**
   * The definition the weights were trained from. It types the result (the head labels), and the loader checks
   * that its hash matches the file (`WEIGHTS_DEFINITION_MISMATCH`). Without it the result is untyped.
   */
  readonly definition?: D
  /** A WebGPU entry point for hosts without `navigator.gpu`, such as Node with the `webgpu` package. */
  readonly gpu?: GpuEntryPoint
  /**
   * A device the caller opened, used instead of opening one: no adapter is requested, and `destroy()` leaves it open.
   * Takes precedence over `gpu` and `navigator.gpu`.
   */
  readonly device?: GpuDevice
  /**
   * Rows a retrieve head scores the input against, encoded once at load. Required for a retrieve head
   * (`RUN_TABLE_MISSING`), ignored by other heads. Its ids type the ranking `run` returns.
   */
  readonly table?: readonly TableRow<Id>[]
}

export interface AvailabilityOptions {
  /** The definition of the model `auto` would run: its multiply-adds per token and `input.max` decide the rules. */
  readonly definition: ModelDefinition
  readonly gpu?: GpuEntryPoint
  /** A device the caller opened: `auto` then requests no adapter. */
  readonly device?: GpuDevice
}

/** Options of one `run` on a retrieve model. */
export interface RunOptions {
  /**
   * How many entries of the ranking to return, from the best: a positive integer. Above the row count it returns every
   * row. Every row is still scored. Anything else is `RUN_INPUT_INVALID`, and so is a limit on another head.
   */
  readonly limit?: number | undefined
}

export interface Model<D extends ModelDefinition = ModelDefinition, Id extends string = string> {
  /**
   * With `limit`, the first entries of the ranking `run(input)` returns. Only for a retrieve head, or a model whose
   * definition is not known.
   */
  run(
    input: ModelInput,
    options?: [Extract<D['head'], RetrieveHead>] extends [never] ? never : RunOptions,
  ): Promise<RunResult<ModelOutput<D, Id>>>
  /** Runs may overlap: each gets the result it gets alone. On WebGPU they are submitted in call order. */
  run(input: ModelInput): Promise<RunResult<ModelOutput<D, Id>>>
  inspect(): Inspection
  /**
   * Frees the WebGPU buffers and device once the runs already called have finished. Every later `run` returns
   * `RUN_MODEL_DESTROYED`. Never rejects; calling it again does nothing more.
   */
  destroy(): Promise<void>
}

// ---------------------------------------------------------------------------
// Harness files (plan 3.10, 3.11)

export type CommandName = 'new' | 'loop' | 'promote' | 'parity' | 'inspect' | 'doctor' | 'build'

/** Created once per CLI call in src/cli/main.ts and passed to every harness step. */
export interface CommandContext {
  readonly command: CommandName
  /** The model package folder: `--dir`, else the working directory. */
  readonly dir: string
  readonly positionals: readonly string[]
  readonly flags: Readonly<Record<string, string | boolean>>
  readonly print: (line: string) => void
  readonly printError: (line: string) => void
  /**
   * True when the command runs as the `gpu-engine` process, which exits once it returns: `promote` then keeps the
   * package's output muted until the process exits (SPEC.md section 6, Output mute).
   */
  readonly ownsProcess?: boolean
}

/** A harness command. Resolves to the process exit code. */
export type Command = (ctx: CommandContext) => Promise<number>

/** Scores for one named set: the model, each baseline and the oracle, in one row. Aggregates only. */
export interface SetScores {
  readonly examples: number
  readonly model: number
  readonly baselines: Readonly<Record<string, number>>
  readonly oracle: number
}

/** Set name (one file = one named set) to its scores. */
export type ScoreTable = Readonly<Record<string, SetScores>>

export interface GateLine {
  readonly name: string
  readonly pass: boolean
  readonly detail: string
  readonly code?: DiagnosticCode
}

export type SealLevel = 1 | 2 | 3

export interface PromotedEntry {
  readonly at: string
  readonly commit: string
  readonly weights: string
  readonly definition: string
  readonly dev: Readonly<Record<string, number>>
  readonly test: Readonly<Record<string, number>>
}

export interface GateFile {
  readonly level: SealLevel
  readonly promoted: PromotedEntry | null
}

/** One row of `tries.jsonl`. The key list is closed and holds dev scores only. */
export interface TriesRow {
  readonly at: string
  readonly commit: string
  readonly dirty: boolean
  readonly idea: string
  readonly status: 'kept' | 'dropped' | null
  readonly definition: string
  readonly seeds: readonly number[]
  readonly dev: Readonly<Record<string, number>>
  readonly devScore: number
  readonly devSpread: number
  readonly brotliBytes: number
  readonly macsPerToken: number
  readonly trainSeconds: number
  readonly gate: 'pass' | 'fail'
  /** Only on a try where a seed diverged: the seed to the step where its loss stopped being finite. */
  readonly diverged?: Readonly<Record<string, number>>
}

/** One row of `reads.jsonl`. `examples` rows are counted reads of the test set. */
export interface ReadsRow {
  readonly at: string
  readonly kind: 'digest' | 'examples'
  readonly command: CommandName
  readonly commit: string
  readonly files: readonly string[]
  readonly examples: number
  readonly outcome: 'ok' | 'failed'
}

export interface SetData {
  readonly sha256: string
  readonly examples: number
}

export interface Report {
  readonly name: string
  readonly date: string
  readonly commit: string
  readonly definition: string
  readonly weights: { readonly sha256: string; readonly bytes: number; readonly brotliBytes: number }
  readonly params: number
  readonly macsPerToken: number
  readonly train: {
    readonly seeds: readonly number[]
    readonly chosenSeed: number
    readonly checkpoint: 'best' | 'last'
    readonly steps: number
    readonly seconds: number
    readonly devBySeed: Readonly<Record<string, number>>
  }
  /**
   * Per split kind, per named set: file hash and example count. A retrieve head's `table` file adds its hash and row
   * count; a report written before the table was recorded has none.
   */
  readonly data: Readonly<Record<SetKind, Readonly<Record<string, SetData>>>> & {
    readonly table?: Readonly<Record<string, SetData>>
  }
  readonly dev: ScoreTable
  readonly test: ScoreTable
  readonly gate: readonly GateLine[]
  readonly testReads: number
  readonly level: SealLevel
}

export interface ParityFile {
  readonly date: string
  readonly weights: string
  readonly adapter: string
  readonly tolerance: number
  readonly fixtures: number
  readonly trainerCpu: 'identical'
  readonly maxDifference: number
  readonly decodeDiffers: number
  /** `not run` unless a real GPU run is recorded. Parity runs in Node, so no browser run is ever recorded here. */
  readonly realGpu: string
}
