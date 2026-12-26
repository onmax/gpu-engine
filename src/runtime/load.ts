// loadModel, availability and the internal runLogits. Never reject, never throw (SPEC.md section 9).
// Owner: R1. W1 owns the backend switch (`openBackend`, `autoAvailability`); RH1 adds the table: a retrieve model
// encodes its table at load, except rows a live model already encoded, the CPU scores the rows after the forward pass,
// and WebGPU runs the score step as a tail op with the row vectors after the weights.

import { diagnostic, engineError, GpuEngineError, isRunCode } from '../load-errors.ts'
import { pooledDecode, retrieveDecode, scoreRows, tableIds, tagDecode, topRows } from '../heads/cpu.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, type ForwardScratch } from '../kit/forward.ts'
import { definitionHash, kindOf, plan as planOf } from '../kit/plan.ts'
import { decodeWithPlan } from '../kit/weights-read.ts'
import { infoName, thresholdFor } from './adapter.ts'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, chooseBackend, type Threshold } from './auto.ts'
import { createPreviousRun, nextCapacity, REUSE_MIN_MACS, runCpu, type PreviousRun } from './cpu.ts'
import { shareTable, type SharedRows } from './shared-rows.ts'
import { checkTable, type EncodedTable } from './table.ts'
import type { WebGpuBackend, WebGpuTarget } from './webgpu.ts'
import type {
  Availability,
  AvailabilityOptions,
  BackendRequest,
  FeatureRows,
  GpuDevice,
  GpuEntryPoint,
  Head,
  HeadOutput,
  Inspection,
  LoadOptions,
  Model,
  ModelDefinition,
  ModelInput,
  ModelOutput,
  ModelPlan,
  RunError,
  RunResult,
} from '../types.ts'

/** Raw logits of one run, before the head decodes them, and the number of tokens they cover. */
export interface RawLogits {
  readonly logits: Float32Array
  readonly count: number
}

/** How a loaded model runs: on the CPU, or on a WebGPU device, where `auto` picks per run. */
interface Runner {
  gpu?: WebGpuBackend | undefined
  /** On a model where `auto` picks per run: the adapter's threshold, or the lowest one until `open` finds an adapter. */
  auto?: Threshold | undefined
  /** Opens WebGPU by the `auto` rules for the first run that needs it. Every call returns the one promise. */
  open?: (() => Promise<void>) | undefined
  /** What `open` returned. It never rejects. */
  opening?: Promise<void>
  /** The backend of the latest run (before any run, of the load) and the rule that chose it. */
  chosen: Availability
  /** Deferred threshold choice for `inspect()`, avoiding reason string formatting on every `auto` run. */
  chosenTokens?: number | undefined
  chosenThreshold?: Threshold | undefined
}

interface Ready {
  readonly ok: true
  readonly plan: ModelPlan
  readonly weights: Float32Array
  readonly bytes: number
  readonly runner: Runner
  /** Runs started, so that a run that waited for WebGPU to open knows whether it is still the latest. */
  started: number
  /** Reusable buffers for synchronous CPU runs, allocated lazily and freed by `destroy()`. */
  rowsBuf?: Int32Array | undefined
  cpuScratch?: ForwardScratch | undefined
  cpuScratchCap: number
  /** What the next CPU `run` may reuse. `destroy()` drops it. */
  previous: PreviousRun | undefined
  scoreBuf?: Float32Array | undefined
  readonly labelSet?: ReadonlySet<string>
  /** A retrieve model's table, encoded at load. */
  readonly table?: EncodedTable
  /** Keeps the table's rows findable for later loads. `destroy()` drops it. */
  sharedRows?: SharedRows
}

interface Failed {
  readonly ok: false
  readonly error: RunError
  readonly inspection: Inspection
}

type LoadState = Ready | Failed

const states = new WeakMap<object, LoadState>()
/** Models whose `destroy()` was called. */
const destroyed = new WeakSet<object>()

const destroyedError = (): RunError =>
  diagnostic('RUN_MODEL_DESTROYED', '`destroy()` was called on this model; load the weights again to run it')

function describe(value: unknown): string {
  if (value === null) return 'null'
  if (Array.isArray(value)) return 'an array'
  if (typeof value === 'string') return `'${value}'`
  return typeof value
}

/**
 * The diagnostic of a caught error. A run code thrown on purpose keeps its code. A definition code means the weights
 * file carries a definition that fails its checks, so the file is `WEIGHTS_FORMAT_INVALID`. Anything else is
 * `RUN_FAILED`, its message naming the original code (SPEC.md section 9).
 */
function toRunError(error: unknown): RunError {
  if (error instanceof GpuEngineError) {
    const { code, message } = error.diagnostic
    if (isRunCode(code)) return { ...error.diagnostic, code }
    if (code.startsWith('DEFINE_')) {
      return diagnostic('WEIGHTS_FORMAT_INVALID', `the definition in the file fails a check: ${code}: ${message}`)
    }
    return diagnostic('RUN_FAILED', `${code}: ${message}`)
  }
  return diagnostic('RUN_FAILED', error instanceof Error ? error.message : String(error))
}

/**
 * The public types name only `requestAdapter`, so the declarations need no WebGPU types. Any value with that method is
 * taken as the host's WebGPU entry point, as `navigator.gpu` is.
 */
function isWebGpu(entry: GpuEntryPoint): entry is GPU {
  return typeof entry.requestAdapter === 'function'
}

/** `options.gpu`, else `navigator.gpu` where the host has one. */
function entryPoint(gpu: GpuEntryPoint | undefined): GPU | undefined {
  if (gpu !== undefined) return isWebGpu(gpu) ? gpu : undefined
  return typeof navigator === 'undefined' ? undefined : navigator.gpu
}

const NO_ENTRY_POINT = 'no `gpu` option with a `requestAdapter` method was passed and `navigator.gpu` is undefined'
const NO_TARGET = { kind: 'none', why: NO_ENTRY_POINT } as const

/** The members the runtime uses first on a device. The public `GpuDevice` names only `queue` and `lost`. */
function isDevice(value: unknown): value is GPUDevice {
  if (typeof value !== 'object' || value === null) return false
  const queue: unknown = Reflect.get(value, 'queue')
  const lost: unknown = Reflect.get(value, 'lost')
  const methods = ['createBuffer', 'createShaderModule', 'pushErrorScope', 'popErrorScope']
  return (
    typeof queue === 'object' &&
    queue !== null &&
    typeof lost === 'object' &&
    lost !== null &&
    typeof Reflect.get(lost, 'then') === 'function' &&
    methods.every((method) => typeof Reflect.get(value, method) === 'function')
  )
}

/** Where WebGPU runs: the caller's device, else an entry point to open one on, else why there is neither. */
type Target =
  | { readonly kind: 'device'; readonly device: GPUDevice }
  | { readonly kind: 'entry'; readonly entry: GPU }
  | { readonly kind: 'none'; readonly why: string }

function targetOf(options: { readonly gpu?: GpuEntryPoint; readonly device?: GpuDevice }): Target {
  const device = options.device
  if (device !== undefined) {
    if (isDevice(device)) return { kind: 'device', device }
    return {
      kind: 'none',
      why: `\`device\` is ${describe(device)} without the required \`queue\`, \`lost\` promise or createBuffer, createShaderModule, pushErrorScope and popErrorScope methods, so it is not a GPUDevice`,
    }
  }
  const entry = entryPoint(options.gpu)
  return entry === undefined ? NO_TARGET : { kind: 'entry', entry }
}

/** Opens WebGPU on the target lazily, so CPU-only runs and initial app bundles never load WebGPU or WGSL code. */
async function openWebGpu(
  target: WebGpuTarget,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: EncodedTable | undefined,
): Promise<RunResult<{ readonly backend: WebGpuBackend; readonly where: string }>> {
  let webgpu: typeof import('./webgpu.ts')
  try {
    webgpu = await import('./webgpu.ts')
  } catch (error) {
    // The chunk can fail to load: offline, or a deploy that removed it. `auto` then runs on the CPU.
    const reason = error instanceof Error ? error.message : String(error)
    return [diagnostic('RUN_GPU_FAILED', `the WebGPU code did not load: ${reason}`), undefined]
  }
  return webgpu.openWebGpuTarget(target, modelPlan, weights, table)
}

function autoCpu(rule: string, detail: string): Availability {
  return { backend: 'cpu', reason: `auto chose cpu by the rule "${rule}": ${detail}` }
}

/** A run below it is a CPU run on every adapter. */
const LOWEST: Threshold = { name: 'AUTO_WEBGPU_HARDWARE_MIN_MACS', macs: AUTO_WEBGPU_HARDWARE_MIN_MACS }

/** The CPU choice of a model whose longest run stays below `threshold`, else undefined. `where` ends the reason. */
function belowAtMax(modelPlan: ModelPlan, threshold: Threshold, where = ''): Availability | undefined {
  const longest = chooseBackend(modelPlan.macsPerToken, modelPlan.maxTokens, threshold)
  if (longest.backend === 'webgpu') return undefined
  return { ...longest, reason: `${longest.reason}, at input.max, the most tokens a run can have${where}` }
}

/** The adapter info of a device or adapter. A getter that throws names nothing. */
function infoOf(read: () => GPUAdapterInfo | undefined): GPUAdapterInfo | undefined {
  try {
    return read()
  } catch {
    return undefined
  }
}

type AutoTarget =
  | { readonly kind: 'cpu'; readonly chosen: Availability }
  | { readonly kind: 'webgpu'; readonly target: WebGpuTarget; readonly threshold: Threshold }

function onCpu(chosen: Availability): AutoTarget {
  return { kind: 'cpu', chosen }
}

/**
 * `auto` rules 1 to 4, for `loadModel` and `availability` alike. The hardware threshold is the
 * lowest one, so a model that cannot reach it takes the CPU before an adapter is requested. The adapter then names its
 * own threshold, before a device opens or the WebGPU code loads.
 */
async function autoTarget(target: Target, modelPlan: ModelPlan): Promise<AutoTarget> {
  if (target.kind === 'none') return onCpu(autoCpu('no WebGPU entry point', target.why))
  const small = belowAtMax(modelPlan, LOWEST)
  if (small !== undefined) return onCpu(small)
  let found: WebGpuTarget = target
  let info: GPUAdapterInfo | undefined
  if (target.kind === 'device') {
    info = infoOf(() => target.device.adapterInfo)
  } else {
    let adapter: GPUAdapter | null
    try {
      adapter = await target.entry.requestAdapter()
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error)
      return onCpu(autoCpu('no WebGPU adapter', `RUN_BACKEND_UNAVAILABLE: requestAdapter failed: ${reason}`))
    }
    if (!adapter) {
      return onCpu(autoCpu('no WebGPU adapter', 'RUN_BACKEND_UNAVAILABLE: the WebGPU entry point found no adapter'))
    }
    const { entry } = target
    found = { kind: 'adapter', adapter, entry }
    info = infoOf(() => adapter.info)
  }
  const threshold = thresholdFor(info)
  const below = belowAtMax(modelPlan, threshold, `, on ${infoName(info)}`)
  return below === undefined ? { kind: 'webgpu', target: found, threshold } : onCpu(below)
}

/** A backend request the switch knows, or the error for any other value. */
function checkRequest(request: unknown): RunResult<BackendRequest> {
  if (request === 'cpu' || request === 'webgpu' || request === 'auto') return [undefined, request]
  return [
    diagnostic('RUN_BACKEND_UNAVAILABLE', `backend is ${describe(request)}, expected 'auto', 'webgpu' or 'cpu'`),
    undefined,
  ]
}

/** The backend a request runs on, with a WebGPU device when it needs one, or why it cannot run. */
async function openBackend(
  request: BackendRequest,
  target: Target,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: EncodedTable | undefined,
): Promise<RunResult<Runner>> {
  if (request === 'cpu') return [undefined, { chosen: { backend: 'cpu', reason: "backend 'cpu' was requested" } }]
  if (request === 'webgpu') {
    if (target.kind === 'none') {
      const missing = target.why === NO_ENTRY_POINT ? 'there is no WebGPU entry point' : 'there is no WebGPU device'
      return [
        diagnostic('RUN_BACKEND_UNAVAILABLE', `backend 'webgpu' was requested, and ${missing}: ${target.why}`),
        undefined,
      ]
    }
    const [error, opened] = await openWebGpu(target, modelPlan, weights, table)
    if (error) return [{ ...error, message: `backend 'webgpu' was requested: ${error.message}` }, undefined]
    return [
      undefined,
      {
        gpu: opened.backend,
        chosen: { backend: 'webgpu', reason: `backend 'webgpu' was requested, running on ${opened.where}` },
      },
    ]
  }
  if (target.kind !== 'entry') return [undefined, await openAuto(target, modelPlan, weights, table)]
  const small = belowAtMax(modelPlan, LOWEST)
  return [undefined, small === undefined ? lateAuto(target, modelPlan, weights, table) : { chosen: small }]
}

/** Applies the `auto` rules and opens WebGPU when they pick it. */
async function openAuto(
  target: Target,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: EncodedTable | undefined,
): Promise<Runner> {
  const choice = await autoTarget(target, modelPlan)
  if (choice.kind === 'cpu') return { chosen: choice.chosen }
  const { threshold } = choice
  const [error, opened] = await openWebGpu(choice.target, modelPlan, weights, table)
  if (error) return { chosen: failedToStart(error) }
  return {
    gpu: opened.backend,
    auto: threshold,
    chosen: {
      backend: 'webgpu',
      reason: `auto opened WebGPU on ${opened.where} and picks per run: webgpu when ${modelPlan.macsPerToken} multiply-adds per token * tokens >= ${threshold.name} = ${threshold.macs}, else cpu; no run yet`,
    },
  }
}

const failedToStart = (error: RunError): Availability =>
  autoCpu('WebGPU failed to start', `${error.code}: ${error.message}`)

/** A runner that opens nothing until a run reaches the lowest threshold: an app may only ever make shorter runs. */
function lateAuto(
  target: Target,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: EncodedTable | undefined,
): Runner {
  const start = async () => {
    try {
      const { gpu, auto, chosen } = await openAuto(target, modelPlan, weights, table)
      runner.gpu = gpu
      runner.auto = auto
      if (gpu === undefined) {
        runner.chosenThreshold = undefined
        runner.chosen = chosen
      }
    } catch (error) {
      runner.auto = undefined
      runner.chosenThreshold = undefined
      runner.chosen = failedToStart(toRunError(error))
    }
  }
  const runner: Runner = {
    auto: LOWEST,
    open: () => (runner.opening ??= Promise.resolve().then(start)),
    chosen: {
      backend: 'cpu',
      reason: `auto picks per run and WebGPU is not open yet: the first run where ${modelPlan.macsPerToken} multiply-adds per token * tokens >= ${LOWEST.name} = ${LOWEST.macs} requests an adapter, cpu below`,
    },
  }
  return runner
}

/**
 * The `auto` choice for a definition before its weights load: rules 1 and 2 and the adapter half of rule 3, without
 * opening a device. A caller's device skips the adapter. A definition that cannot be planned answers the CPU with its
 * code.
 */
async function autoAvailability(definition: ModelDefinition | undefined, target: Target): Promise<Availability> {
  if (target.kind === 'none') return autoCpu('no WebGPU entry point', target.why)
  let modelPlan: ModelPlan
  try {
    if (typeof definition !== 'object' || definition === null) {
      throw engineError('RUN_FAILED', `definition is ${describe(definition)}, expected a model definition`)
    }
    // A definition from plain JavaScript is checked by `plan`, which throws a coded error for a bad field.
    modelPlan = planOf(definition)
  } catch (error) {
    const { code, message } = toRunError(error)
    return { backend: 'cpu', reason: `auto cannot choose for this definition, so it answers cpu: ${code}: ${message}` }
  }
  const choice = await autoTarget(target, modelPlan)
  if (choice.kind === 'cpu') return choice.chosen
  const { threshold } = choice
  const rule = target.kind === 'device' ? 'WebGPU device given' : 'WebGPU adapter found'
  const from = Math.ceil(threshold.macs / modelPlan.macsPerToken)
  return {
    backend: 'webgpu',
    reason: `auto chose webgpu by the rule "${rule}": the model opens WebGPU and picks per run, webgpu from ${from} tokens (${modelPlan.macsPerToken} multiply-adds per token * tokens >= ${threshold.name} = ${threshold.macs}), cpu below`,
  }
}

/** True for a Uint8Array from any realm (a worker, an iframe, `node:vm`), where `instanceof` is false. */
function isUint8Array(value: unknown): value is Uint8Array {
  return ArrayBuffer.isView(value) && Object.prototype.toString.call(value) === '[object Uint8Array]'
}

/** True for an ArrayBuffer from any realm. */
function isArrayBuffer(value: unknown): value is ArrayBuffer {
  return Object.prototype.toString.call(value) === '[object ArrayBuffer]'
}

function toBytes(weights: unknown): Uint8Array {
  if (isUint8Array(weights)) return weights
  if (isArrayBuffer(weights)) return new Uint8Array(weights)
  throw engineError(
    'WEIGHTS_FORMAT_INVALID',
    `weights is ${describe(weights)}, expected a Uint8Array or an ArrayBuffer`,
  )
}

function checkDefinition(definition: ModelDefinition | undefined, hash: string): void {
  if (definition === undefined) return
  if (typeof definition !== 'object' || definition === null) {
    throw engineError(
      'WEIGHTS_DEFINITION_MISMATCH',
      `definition is ${describe(definition)}, expected a model definition`,
    )
  }
  let expected: string
  try {
    expected = definitionHash(definition)
  } catch {
    throw engineError('WEIGHTS_DEFINITION_MISMATCH', 'the definition passed to loadModel cannot be hashed')
  }
  if (expected !== hash) {
    throw engineError(
      'WEIGHTS_DEFINITION_MISMATCH',
      `the file hash is ${hash}, the definition passed to loadModel hashes to ${expected}`,
    )
  }
}

async function load(weights: unknown, options: Partial<LoadOptions> | undefined): Promise<LoadState> {
  const settings = options ?? {}
  const [requestError, request] = checkRequest(settings.backend)
  let bytes = 0
  let macs = 0
  const failed = (error: RunError): Failed => ({
    ok: false,
    error,
    inspection: {
      backend: request === 'webgpu' ? 'webgpu' : 'cpu',
      reason: `the model did not load: ${error.code}: ${error.message}`,
      bytes,
      macs,
    },
  })
  try {
    const view = toBytes(weights)
    bytes = view.byteLength
    const { hash, plan: modelPlan, weights: values } = decodeWithPlan(view)
    checkDefinition(settings.definition, hash)
    macs = modelPlan.macsPerToken
    if (requestError) return failed(requestError)
    const rows = modelPlan.definition.head.kind === 'retrieve' ? checkTable(settings.table) : undefined
    const target = request === 'cpu' ? NO_TARGET : targetOf(settings)
    // The encode yields, so every option is read above it.
    const shared = rows === undefined ? undefined : await shareTable(modelPlan, values, rows)
    const table = shared?.table
    const usedWeights = shared?.rows.weights ?? values
    const [backendError, runner] = await openBackend(request, target, modelPlan, usedWeights, table)
    if (backendError) return failed(backendError)
    const head = modelPlan.definition.head
    const labelSet = head.kind === 'pooled' && 'labels' in head ? new Set<string>(head.labels) : undefined
    return {
      ok: true,
      plan: modelPlan,
      weights: usedWeights,
      bytes,
      runner,
      started: 0,
      cpuScratchCap: 0,
      previous: request === 'webgpu' ? undefined : createPreviousRun(modelPlan),
      ...(labelSet === undefined ? {} : { labelSet }),
      ...(table === undefined ? {} : { table }),
      ...(shared === undefined ? {} : { sharedRows: shared.rows }),
    }
  } catch (error) {
    return failed(toRunError(error))
  }
}

function inspectionOf(state: LoadState): Inspection {
  if (!state.ok) return state.inspection
  const { runner } = state
  const chosen =
    runner.chosenThreshold === undefined
      ? runner.chosen
      : chooseBackend(state.plan.macsPerToken, runner.chosenTokens ?? 0, runner.chosenThreshold)
  return {
    ...chosen,
    bytes: state.bytes,
    macs: state.plan.macsPerToken,
    inputMax: state.plan.definition.input.max,
    head: state.plan.definition.head.kind,
  }
}

/** Pre-sizes `rowsBuf` for short string inputs so `featurize` takes its single-pass path without over-allocating. */
const PREALLOC_STRING_MAX = 4096

function featurizeForRun(state: Ready, input: ModelInput): FeatureRows {
  const { plan } = state
  const { slots, maxTokens } = plan
  if (typeof input === 'string') {
    const upper = Math.min(maxTokens, input.length)
    if (
      upper > 0 &&
      upper <= PREALLOC_STRING_MAX &&
      (state.rowsBuf === undefined || state.rowsBuf.length < upper * slots)
    ) {
      const cur = state.rowsBuf === undefined ? 0 : state.rowsBuf.length / slots
      state.rowsBuf = new Int32Array(nextCapacity(cur, upper, maxTokens) * slots)
    }
  }
  return featurize(plan.definition.input, input, state.rowsBuf)
}

/** Runs one CPU pass, growing reusable buffers on demand when `reuseBuffers` is true. */
function runCpuSync(
  state: Ready,
  rows: FeatureRows,
  reuseBuffers: boolean,
): { readonly logits: Float32Array; readonly length: number } {
  const { plan, table } = state
  const { count } = rows
  let scratch: ForwardScratch | undefined
  let previous: PreviousRun | undefined
  let scoreBuf: Float32Array | undefined
  if (reuseBuffers) {
    if (rows.rows !== state.rowsBuf && count > 0) {
      const cur = state.rowsBuf === undefined ? 0 : state.rowsBuf.length / plan.slots
      const cap = nextCapacity(cur, count, plan.maxTokens)
      state.rowsBuf = rows.rows.length >= cap * plan.slots ? rows.rows : new Int32Array(cap * plan.slots)
    }
    previous = state.previous
    const canReuse =
      previous !== undefined &&
      previous.outputs !== undefined &&
      count <= previous.room &&
      plan.macsPerToken * count >= REUSE_MIN_MACS
    if (!canReuse) {
      if (state.cpuScratch === undefined || count > state.cpuScratchCap) {
        const cap = nextCapacity(state.cpuScratchCap, count, plan.maxTokens)
        state.cpuScratch = createForwardScratch(plan, cap)
        state.cpuScratchCap = cap
      }
      scratch = state.cpuScratch
    }
    if (table !== undefined) scoreBuf = state.scoreBuf ??= new Float32Array(table.rows)
  }
  const out = runCpu(plan, state.weights, rows, scratch, previous)
  const logits = table === undefined ? out : scoreRows(out, table.vectors, table.rows, table.size, scoreBuf)
  return { logits, length: outputLogitCount(plan, count, table) }
}

async function runGpuOrOpen(
  state: Ready,
  rows: FeatureRows,
  started: number,
): Promise<RunResult<Float32Array | undefined>> {
  const { runner, plan } = state
  const work = plan.macsPerToken * rows.count
  if (runner.open !== undefined && work >= LOWEST.macs) {
    await runner.open()
    // Cleared here, not by `open`, so a run called in between queues behind the ones that waited.
    runner.open = undefined
  }
  const useGpu =
    runner.gpu !== undefined &&
    (runner.auto === undefined ? runner.chosen.backend === 'webgpu' : work >= runner.auto.macs)
  if (started === state.started && runner.auto !== undefined) {
    runner.chosenTokens = rows.count
    runner.chosenThreshold = runner.auto
  }
  if (!useGpu) return [undefined, undefined]
  const [error, logits, noBuffers] = await runner.gpu!.run(rows)
  if (!error) return [undefined, logits]
  if (runner.auto === undefined || noBuffers === undefined) return [error, undefined]
  if (started === state.started) {
    runner.chosenThreshold = undefined
    runner.chosen = autoCpu('no WebGPU buffers for this length', noBuffers)
  }
  return [undefined, undefined]
}

async function logitsOf(state: LoadState, input: ModelInput): Promise<RunResult<RawLogits>> {
  if (!state.ok) return [state.error, undefined]
  try {
    const rows = featurize(state.plan.definition.input, input)
    const [error, gpuLogits] = await runGpuOrOpen(state, rows, ++state.started)
    if (error) return [error, undefined]
    if (gpuLogits !== undefined) return [undefined, { logits: gpuLogits, count: rows.count }]
    const { table, plan } = state
    const out = runCpu(plan, state.weights, rows)
    const logits =
      table === undefined
        ? out.slice(0, outputLogitCount(plan, rows.count, table))
        : scoreRows(out, table.vectors, table.rows, table.size)
    return [undefined, { logits, count: rows.count }]
  } catch (error) {
    return [toRunError(error), undefined]
  }
}

function decodeHead(
  head: Head,
  logits: Float32Array,
  count: number,
  ids: readonly string[] | undefined,
  limit: number | undefined,
): HeadOutput<Head> {
  switch (head.kind) {
    case 'tag':
      return tagDecode(head, logits, count)
    case 'pooled':
      return pooledDecode(head, logits, count)
    case 'retrieve':
      return limit === undefined ? retrieveDecode(head, logits, count, ids) : topRows(tableIds(ids), logits, limit)
    default:
      throw new Error(`no decode for head kind '${kindOf(head)}'`)
  }
}

/** Whether `output` has the shape and the labels of `head`. */
function matchesHead(output: unknown, head: Head, labelSet: ReadonlySet<string> | undefined): boolean {
  // `tagDecode` picks only from `head.labels` and `retrieveDecode` builds entries from the checked ids and finite scores.
  if (head.kind === 'tag' || head.kind === 'retrieve') return Array.isArray(output)
  if (labelSet !== undefined) return typeof output === 'string' && labelSet.has(output)
  return Array.isArray(output) && output.every((value) => typeof value === 'number')
}

const invalidLimit = (message: string): RunResult<undefined> => [diagnostic('RUN_INPUT_INVALID', message), undefined]

/**
 * The `limit` of a run's second argument, `undefined` without one. A second argument that is not an object is the index
 * of `inputs.map(model.run)`, which has always been ignored.
 */
function limitOf(options: unknown, head: Head): RunResult<number | undefined> {
  let limit: unknown
  let shown: string
  try {
    if (typeof options !== 'object' || options === null || !('limit' in options)) return [undefined, undefined]
    ;({ limit } = options)
    if (limit === undefined) return [undefined, undefined]
    shown = typeof limit === 'number' ? String(limit) : describe(limit)
  } catch {
    // A getter or a proxy may throw anything, so what it threw is not read.
    return invalidLimit('limit cannot be read, expected a positive integer')
  }
  if (head.kind !== 'retrieve')
    return invalidLimit(`limit was passed to a ${head.kind} head, which has no ranking to limit`)
  if (typeof limit !== 'number' || !Number.isInteger(limit) || limit < 1) {
    return invalidLimit(`limit is ${shown}, expected a positive integer`)
  }
  return [undefined, limit]
}

function firstNonFinite(values: Float32Array, length: number): number {
  for (let i = 0; i < length; i++) {
    if (!Number.isFinite(values[i])) return i
  }
  return -1
}

function outputLogitCount(plan: ModelPlan, count: number, table: EncodedTable | undefined): number {
  if (table !== undefined) return table.rows
  const { kind } = plan.definition.head
  return kind === 'pooled' || kind === 'retrieve' ? plan.outWidth : count * plan.outWidth
}

/**
 * Loads a weights file. Never rejects: a model that failed to load returns its load error from every `run`, and
 * `inspect()` names it. The file carries its definition; `options.definition` types the result and must hash the same.
 * A retrieve model needs `options.table`, whose ids type the ranking.
 */
export async function loadModel<D extends ModelDefinition = ModelDefinition, Id extends string = string>(
  weights: Uint8Array | ArrayBuffer,
  options: LoadOptions<D, Id>,
): Promise<Model<D, Id>> {
  const state = await load(weights, options)
  // The head is the one the file carries; when `options.definition` is given it hashed the same, so it is `D`'s head.
  // A retrieve head's ids are the table's, which `Id` types.
  const isOutput = (output: HeadOutput<Head>): output is ModelOutput<D, Id> =>
    state.ok && matchesHead(output, state.plan.definition.head, state.labelSet)
  const model: Model<D, Id> = {
    // A rest parameter keeps `run.length` at 1, for code that reads the arity of a stored `run`.
    async run(input: ModelInput, ...[runOptions]: readonly [options?: unknown]) {
      if (destroyed.has(model)) return [destroyedError(), undefined]
      if (!state.ok) return [state.error, undefined]
      const { head } = state.plan.definition
      const [limitError, limit] = limitOf(runOptions, head)
      if (limitError) return [limitError, undefined]
      let logits: Float32Array
      let count: number
      let logitsLength: number
      try {
        const { runner, plan } = state
        if (runner.gpu !== undefined && runner.auto === undefined) {
          const rows = featurize(plan.definition.input, input)
          count = rows.count
          state.started++
          const [error, gpuLogits] = await runner.gpu.run(rows)
          if (error) return [error, undefined]
          logits = gpuLogits
          logitsLength = gpuLogits.length
        } else {
          const rows = featurizeForRun(state, input)
          count = rows.count
          const started = ++state.started
          const work = plan.macsPerToken * count
          const syncCpu =
            (runner.gpu === undefined && runner.open === undefined) ||
            (runner.open !== undefined ? work < LOWEST.macs : runner.auto === undefined || work < runner.auto.macs)
          if (syncCpu) {
            if (runner.auto !== undefined) {
              runner.chosenTokens = count
              runner.chosenThreshold = runner.auto
            }
            ;({ logits, length: logitsLength } = runCpuSync(state, rows, true))
          } else {
            // Copy before any await so an overlapping CPU run cannot overwrite `state.rowsBuf`.
            const ownRows: FeatureRows =
              rows.rows === state.rowsBuf
                ? { count, slots: rows.slots, rows: rows.rows.slice(0, count * rows.slots) }
                : rows
            const [error, gpuLogits] = await runGpuOrOpen(state, ownRows, started)
            if (error) return [error, undefined]
            if (gpuLogits !== undefined) {
              logits = gpuLogits
              logitsLength = gpuLogits.length
            } else {
              ;({ logits, length: logitsLength } = runCpuSync(state, ownRows, !destroyed.has(model)))
            }
          }
        }
      } catch (caught) {
        return [toRunError(caught), undefined]
      }
      const bad = firstNonFinite(logits, logitsLength)
      if (bad !== -1) {
        const what = head.kind === 'retrieve' ? 'score' : 'logit'
        return [
          diagnostic(
            'RUN_OUTPUT_NONFINITE',
            `${what} ${bad} of ${logitsLength} is ${logits[bad]}, so the ${head.kind} head did not decode it`,
          ),
          undefined,
        ]
      }
      try {
        const output = decodeHead(head, logits, count, state.table?.ids, limit)
        if (isOutput(output)) return [undefined, output]
        return [diagnostic('RUN_FAILED', `the ${head.kind} head decoded to a value outside its labels`), undefined]
      } catch (caught) {
        return [toRunError(caught), undefined]
      }
    },
    inspect: () => inspectionOf(state),
    async destroy() {
      destroyed.add(model)
      if (!state.ok) return
      state.rowsBuf = undefined
      state.cpuScratch = undefined
      state.cpuScratchCap = 0
      state.scoreBuf = undefined
      state.previous = undefined
      delete state.sharedRows
      // The runs that wait for the opening started waiting first, so they reach the backend before it is destroyed.
      if (state.runner.opening !== undefined) await state.runner.opening
      await state.runner.gpu?.destroy()
    },
  }
  states.set(model, state)
  return model
}

/**
 * Which backend `auto` would run a model of `options.definition` on, and the rule that chose it, without loading
 * weights or opening a device. Never rejects.
 */
export async function availability(options: AvailabilityOptions): Promise<Availability> {
  const settings: Partial<AvailabilityOptions> = options ?? {}
  try {
    return await autoAvailability(settings.definition, targetOf(settings))
  } catch {
    return autoAvailability(settings.definition, NO_TARGET)
  }
}

/**
 * Raw logits of one run on a model from `loadModel`, for the parity harness. Internal: not exported from the package
 * entry. Always the whole forward pass: it neither reads nor changes what `run` keeps of the previous run. Never throws.
 */
export async function runLogits(model: Model, input: ModelInput): Promise<RunResult<RawLogits>> {
  const state = states.get(model)
  if (state === undefined) {
    return [diagnostic('RUN_FAILED', 'runLogits was given an object that loadModel did not return'), undefined]
  }
  if (destroyed.has(model)) return [destroyedError(), undefined]
  return logitsOf(state, input)
}
