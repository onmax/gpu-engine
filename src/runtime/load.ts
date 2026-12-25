// loadModel, availability and the internal runLogits. Never reject, never throw (SPEC.md section 9).
// Owner: R1. W1 owns the backend switch (`openBackend`, `autoAvailability`); RH1 adds the table: a retrieve model
// encodes its table at load and the new texts of a later one in `replaceTable`, the CPU scores the rows after the
// forward pass, and WebGPU runs the score step as a tail op with the row vectors after the weights.

import { diagnostic, engineError, GpuEngineError, isRunCode } from '../load-errors.ts'
import { pooledDecode, retrieveDecode, scoreRows, tagDecode } from '../heads/cpu.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, type ForwardScratch } from '../kit/forward.ts'
import { definitionHash, kindOf, plan as planOf } from '../kit/plan.ts'
import { decodeWithPlan } from '../kit/weights.ts'
import { infoName, thresholdFor } from './adapter.ts'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, chooseBackend, type Threshold } from './auto.ts'
import { runCpu } from './cpu.ts'
import { checkTable, encodeTable, reencodeTable, type EncodedTable } from './table.ts'
import type { WebGpuBackend, WebGpuTarget } from './webgpu.ts'
import type {
  Availability,
  AvailabilityOptions,
  BackendRequest,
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
  TableRow,
} from '../types.ts'

/** Raw logits of one run, before the head decodes them, and the number of tokens they cover. */
export interface RawLogits {
  readonly logits: Float32Array
  readonly count: number
  /** The ids of the table a retrieve run scored against. */
  readonly ids?: readonly string[]
}

/** A WebGPU backend and the table its score step holds, replaced as one value so a run never mixes two tables. */
interface GpuServing {
  readonly backend: WebGpuBackend
  readonly table: EncodedTable | undefined
}

/** How a loaded model runs: on the CPU, or on a WebGPU device, where `auto` picks per run. */
interface Runner {
  /**
   * What a run started now answers from, pending while a `replaceTable` works, on either backend `auto` picks. Never
   * rejects. Each run and replacement awaits the promise it finds here, so they go in call order.
   */
  gpu?: Promise<GpuServing>
  /** The adapter's threshold, on a model where `auto` picks per run. */
  readonly auto?: Threshold
  /** The backend of the latest run (before any run, of the load) and the rule that chose it. */
  chosen: Availability
}

interface Ready {
  readonly ok: true
  readonly plan: ModelPlan
  readonly weights: Float32Array
  readonly bytes: number
  readonly runner: Runner
  /** Reusable buffers for synchronous CPU runs; never returned directly to callers. */
  readonly rowsBuf: Int32Array
  readonly cpuScratch: ForwardScratch
  scoreBuf?: Float32Array
  readonly labelSet?: ReadonlySet<string>
  /** The table a model without WebGPU scores against; with WebGPU it is in `runner.gpu`. */
  table?: EncodedTable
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
  const small = belowAtMax(modelPlan, {
    name: 'AUTO_WEBGPU_HARDWARE_MIN_MACS',
    macs: AUTO_WEBGPU_HARDWARE_MIN_MACS,
  })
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
        gpu: Promise.resolve({ backend: opened.backend, table }),
        chosen: { backend: 'webgpu', reason: `backend 'webgpu' was requested, running on ${opened.where}` },
      },
    ]
  }
  const choice = await autoTarget(target, modelPlan)
  if (choice.kind === 'cpu') return [undefined, { chosen: choice.chosen }]
  const { threshold } = choice
  const [error, opened] = await openWebGpu(choice.target, modelPlan, weights, table)
  if (error) return [undefined, { chosen: autoCpu('WebGPU failed to start', `${error.code}: ${error.message}`) }]
  return [
    undefined,
    {
      gpu: Promise.resolve({ backend: opened.backend, table }),
      auto: threshold,
      chosen: {
        backend: 'webgpu',
        reason: `auto opened WebGPU on ${opened.where} and picks per run: webgpu when ${modelPlan.macsPerToken} multiply-adds per token * tokens >= ${threshold.name} = ${threshold.macs}, else cpu; no run yet`,
      },
    },
  ]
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
    const table =
      modelPlan.definition.head.kind === 'retrieve'
        ? encodeTable(modelPlan, values, checkTable(settings.table))
        : undefined
    const target = request === 'cpu' ? NO_TARGET : targetOf(settings)
    const [backendError, runner] = await openBackend(request, target, modelPlan, values, table)
    if (backendError) return failed(backendError)
    const head = modelPlan.definition.head
    const labelSet = 'labels' in head ? new Set<string>(head.labels) : undefined
    return {
      ok: true,
      plan: modelPlan,
      weights: values,
      bytes,
      runner,
      rowsBuf: new Int32Array(modelPlan.maxTokens * modelPlan.slots),
      cpuScratch: createForwardScratch(modelPlan),
      ...(table === undefined || runner.gpu !== undefined ? {} : { scoreBuf: new Float32Array(table.rows) }),
      ...(labelSet === undefined ? {} : { labelSet }),
      ...(table === undefined || runner.gpu !== undefined ? {} : { table }),
    }
  } catch (error) {
    return failed(toRunError(error))
  }
}

function inspectionOf(state: LoadState): Inspection {
  if (!state.ok) return state.inspection
  return {
    ...state.runner.chosen,
    bytes: state.bytes,
    macs: state.plan.macsPerToken,
    inputMax: state.plan.definition.input.max,
    head: state.plan.definition.head.kind,
  }
}

async function logitsOf(state: LoadState, input: ModelInput): Promise<RunResult<RawLogits>> {
  if (!state.ok) return [state.error, undefined]
  try {
    const rows = featurize(state.plan.definition.input, input)
    const { runner } = state
    // This run's choice stays local; `inspect()` reads the choice of the latest run started.
    const choice =
      runner.gpu !== undefined && runner.auto !== undefined
        ? chooseBackend(state.plan.macsPerToken, rows.count, runner.auto)
        : runner.chosen
    runner.chosen = choice
    // Without WebGPU nothing is awaited: a `replaceTable` called after this run must not change the table it reads.
    const serving = runner.gpu === undefined ? undefined : await runner.gpu
    const table = serving === undefined ? state.table : serving.table
    const ids = table === undefined ? {} : { ids: table.ids }
    if (serving === undefined || choice.backend === 'cpu') {
      const out = runCpu(state.plan, state.weights, rows)
      const logits = table === undefined ? out : scoreRows(out, table.vectors, table.rows, table.size)
      return [undefined, { logits, count: rows.count, ...ids }]
    }
    const [error, logits] = await serving.backend.run(rows)
    if (error) return [error, undefined]
    return [undefined, { logits, count: rows.count, ...ids }]
  } catch (error) {
    return [toRunError(error), undefined]
  }
}

/** The serving value after one replacement: the new one, or the old one with the error. Never rejects. */
async function swapOnGpu(
  gpu: Promise<GpuServing>,
  modelPlan: ModelPlan,
  weights: Float32Array,
  rows: readonly TableRow[],
  cancelled: () => RunError | undefined,
): Promise<{ readonly serving: GpuServing; readonly error?: RunError }> {
  const old = await gpu
  const stopped = cancelled()
  if (stopped) return { serving: old, error: stopped }
  try {
    if (old.table === undefined) throw new Error('the model has no table to replace')
    const table = reencodeTable(modelPlan, weights, rows, old.table)
    const [error, backend] = await old.backend.replaceTable(table, cancelled)
    return error ? { serving: old, error } : { serving: { backend, table } }
  } catch (error) {
    return { serving: old, error: toRunError(error) }
  }
}

function decodeHead(
  head: Head,
  logits: Float32Array,
  count: number,
  ids: readonly string[] | undefined,
): HeadOutput<Head> {
  switch (head.kind) {
    case 'tag':
      return tagDecode(head, logits, count)
    case 'pooled':
      return pooledDecode(head, logits, count)
    case 'retrieve':
      return retrieveDecode(head, logits, count, ids)
    default:
      throw new Error(`no decode for head kind '${kindOf(head)}'`)
  }
}

/** Whether `output` has the shape and the labels of `head`. */
function matchesHead(output: unknown, head: Head, labelSet: ReadonlySet<string> | undefined): boolean {
  if (head.kind === 'tag') {
    if (!Array.isArray(output) || labelSet === undefined) return false
    for (let i = 0; i < output.length; i++) {
      const item: unknown = output[i]
      if (typeof item !== 'string' || !labelSet.has(item)) return false
    }
    return true
  }
  if (head.kind === 'retrieve') {
    if (!Array.isArray(output)) return false
    for (let i = 0; i < output.length; i++) {
      const match: unknown = output[i]
      if (
        typeof match !== 'object' ||
        match === null ||
        !('id' in match) ||
        typeof match.id !== 'string' ||
        !('score' in match) ||
        typeof match.score !== 'number'
      ) {
        return false
      }
    }
    return true
  }
  if (labelSet !== undefined) return typeof output === 'string' && labelSet.has(output)
  return Array.isArray(output) && output.every((value) => typeof value === 'number')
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
    async run(input) {
      if (destroyed.has(model)) return [destroyedError(), undefined]
      if (!state.ok) return [state.error, undefined]
      const { head } = state.plan.definition
      let logits: Float32Array
      let count: number
      let logitsLength: number
      let ids: readonly string[] | undefined
      if (state.runner.gpu === undefined) {
        try {
          const rows = featurize(state.plan.definition.input, input, state.rowsBuf)
          count = rows.count
          const out = runCpu(state.plan, state.weights, rows, state.cpuScratch)
          const { table } = state
          logits = table === undefined ? out : scoreRows(out, table.vectors, table.rows, table.size, state.scoreBuf)
          logitsLength = outputLogitCount(state.plan, count, table)
          ids = table?.ids
        } catch (caught) {
          return [toRunError(caught), undefined]
        }
      } else {
        const [error, raw] = await logitsOf(state, input)
        if (error) return [error, undefined]
        logits = raw.logits
        count = raw.count
        logitsLength = logits.length
        ids = raw.ids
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
        const output = decodeHead(head, logits, count, ids)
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
      // Waits for the runs and the replacement already called; the replacement sees `destroyed` and keeps the old table.
      const serving = await state.runner.gpu
      await serving?.backend.destroy()
    },
  }
  states.set(model, state)
  return model
}

/**
 * Gives a loaded retrieve model the whole new table, encoding only the texts the current one does not hold. Runs called
 * before it answer from the old table, runs called after it from the new one. On an error the old table stays:
 * `RUN_TABLE_MISSING` for a bad table, `RUN_FAILED` for another head, `RUN_MODEL_DESTROYED` when `destroy()` is called
 * before it is done. Never rejects. `Row` takes the model's ids without widening them, so the ranking's type stays true.
 */
export async function replaceTable<D extends ModelDefinition, Id extends string, Row extends Id>(
  model: Model<D, Id>,
  table: readonly TableRow<Row>[],
): Promise<RunResult<undefined>> {
  const state = states.get(model)
  if (state === undefined) {
    return [diagnostic('RUN_FAILED', 'replaceTable was given an object that loadModel did not return'), undefined]
  }
  if (destroyed.has(model)) return [destroyedError(), undefined]
  if (!state.ok) return [state.error, undefined]
  const { plan: modelPlan, weights, runner } = state
  const { kind } = modelPlan.definition.head
  if (kind !== 'retrieve') {
    return [diagnostic('RUN_FAILED', `a ${kind} head has no table to replace, only a retrieve head does`), undefined]
  }
  try {
    // Copies the rows now, so changing the array later has no effect.
    const rows = checkTable(table)
    if (runner.gpu === undefined) {
      if (state.table === undefined) throw new Error('the model has no table to replace')
      const next = reencodeTable(modelPlan, weights, rows, state.table)
      state.scoreBuf = new Float32Array(next.rows)
      state.table = next
      return [undefined, undefined]
    }
    const cancelled = () => (destroyed.has(model) ? destroyedError() : undefined)
    const swap = swapOnGpu(runner.gpu, modelPlan, weights, rows, cancelled)
    runner.gpu = swap.then(({ serving }) => serving)
    const { error } = await swap
    return error === undefined ? [undefined, undefined] : [error, undefined]
  } catch (error) {
    return [toRunError(error), undefined]
  }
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
 * entry. Never throws.
 */
export async function runLogits(model: Model, input: ModelInput): Promise<RunResult<RawLogits>> {
  const state = states.get(model)
  if (state === undefined) {
    return [diagnostic('RUN_FAILED', 'runLogits was given an object that loadModel did not return'), undefined]
  }
  if (destroyed.has(model)) return [destroyedError(), undefined]
  return logitsOf(state, input)
}
