// loadModel, availability and the internal runLogits. Never reject, never throw (SPEC.md section 9).
// Owner: R1. W1 adds the WebGPU branches to `resolveBackend`; RH1 adds the table.

import { diagnostic, engineError, GpuEngineError } from '../errors.ts'
import { headForwardOps } from '../heads/index.ts'
import { featurize } from '../kit/featurize.ts'
import { definitionHash, kindOf, plan as planOf } from '../kit/plan.ts'
import { decode, dequantize } from '../kit/weights.ts'
import { runCpu } from './cpu.ts'
import type {
  Availability,
  AvailabilityOptions,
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

interface Ready {
  readonly ok: true
  readonly plan: ModelPlan
  readonly weights: Float32Array
  readonly inspection: Inspection
}

interface Failed {
  readonly ok: false
  readonly error: RunError
  readonly inspection: Inspection
}

type LoadState = Ready | Failed

const states = new WeakMap<object, LoadState>()

function describe(value: unknown): string {
  if (value === null) return 'null'
  if (Array.isArray(value)) return 'an array'
  if (typeof value === 'string') return `'${value}'`
  return typeof value
}

/** The diagnostic of a caught error. Codes thrown on purpose keep their code; anything else is `RUN_FAILED`. */
function toRunError(error: unknown): RunError {
  if (error instanceof GpuEngineError) return error.diagnostic
  return diagnostic('RUN_FAILED', error instanceof Error ? error.message : String(error))
}

/** `options.gpu`, else `navigator.gpu` where the host has one. */
function entryPoint(gpu: GPU | undefined): GPU | undefined {
  if (gpu !== undefined) return gpu
  return typeof navigator === 'undefined' ? undefined : navigator.gpu
}

/** The `auto` rule. Each branch names the rule that chose the backend. */
function autoBackend(gpu: GPU | undefined): Availability {
  if (entryPoint(gpu) === undefined) {
    return {
      backend: 'cpu',
      reason:
        'auto chose cpu by the rule "no WebGPU entry point": no `gpu` option was passed and `navigator.gpu` is undefined',
    }
  }
  return {
    backend: 'cpu',
    reason:
      'auto chose cpu by the rule "WebGPU backend pending": a WebGPU entry point was found, and this build runs every model on the CPU until its WebGPU backend lands',
  }
}

/** The backend a request runs on, or why it cannot run. */
function resolveBackend(request: unknown, gpu: GPU | undefined): RunResult<Availability> {
  switch (request) {
    case 'cpu':
      return [undefined, { backend: 'cpu', reason: "backend 'cpu' was requested" }]
    case 'webgpu':
      return [
        diagnostic(
          'RUN_BACKEND_UNAVAILABLE',
          "backend 'webgpu' was requested, and this build has no WebGPU backend yet",
        ),
        undefined,
      ]
    case 'auto':
      return [undefined, autoBackend(gpu)]
    default:
      return [
        diagnostic('RUN_BACKEND_UNAVAILABLE', `backend is ${describe(request)}, expected 'auto', 'webgpu' or 'cpu'`),
        undefined,
      ]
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

function load(weights: unknown, options: Partial<LoadOptions> | undefined): LoadState {
  const settings = options ?? {}
  const [backendError, backend] = resolveBackend(settings.backend, settings.gpu)
  let bytes = 0
  let macs = 0
  const failed = (error: RunError): Failed => ({
    ok: false,
    error,
    inspection: {
      backend: backend?.backend ?? 'cpu',
      reason: `the model did not load: ${error.code}: ${error.message}`,
      bytes,
      macs,
    },
  })
  try {
    const view = toBytes(weights)
    bytes = view.byteLength
    const file = decode(view)
    checkDefinition(settings.definition, file.hash)
    const modelPlan = planOf(file.definition)
    macs = modelPlan.macsPerToken
    const values = dequantize(file, modelPlan)
    if (backendError) return failed(backendError)
    return { ok: true, plan: modelPlan, weights: values, inspection: { ...backend, bytes, macs } }
  } catch (error) {
    return failed(toRunError(error))
  }
}

function logitsOf(state: LoadState, input: ModelInput): RunResult<RawLogits> {
  if (!state.ok) return [state.error, undefined]
  try {
    const rows = featurize(state.plan.definition.input, input)
    return [undefined, { logits: runCpu(state.plan, state.weights, rows), count: rows.count }]
  } catch (error) {
    return [toRunError(error), undefined]
  }
}

function decodeHead(head: Head, logits: Float32Array, count: number): HeadOutput<Head> {
  switch (head.kind) {
    case 'tag':
      return headForwardOps.tag.decode(head, logits, count)
    case 'pooled':
      return headForwardOps.pooled.decode(head, logits, count)
    case 'retrieve':
      return headForwardOps.retrieve.decode(head, logits, count)
    default:
      throw new Error(`no decode for head kind '${kindOf(head)}'`)
  }
}

/** Whether `output` has the shape and the labels of `head`. */
function matchesHead(output: unknown, head: Head): boolean {
  const labels: readonly unknown[] | undefined = 'labels' in head ? head.labels : undefined
  if (head.kind === 'tag') return Array.isArray(output) && output.every((tag) => labels?.includes(tag) === true)
  if (labels !== undefined) return labels.includes(output)
  return Array.isArray(output) && output.every((value) => typeof value === 'number')
}

/**
 * Loads a weights file. Never rejects: a model that failed to load returns its load error from every `run`, and
 * `inspect()` names it. The file carries its definition; `options.definition` types the result and must hash the same.
 */
export async function loadModel<D extends ModelDefinition = ModelDefinition>(
  weights: Uint8Array | ArrayBuffer,
  options: LoadOptions<D>,
): Promise<Model<D>> {
  const state = load(weights, options)
  // The head is the one the file carries; when `options.definition` is given it hashed the same, so it is `D`'s head.
  const isOutput = (output: HeadOutput<Head>): output is ModelOutput<D> =>
    state.ok && matchesHead(output, state.plan.definition.head)
  const model: Model<D> = {
    async run(input) {
      if (!state.ok) return [state.error, undefined]
      const [error, raw] = logitsOf(state, input)
      if (error) return [error, undefined]
      try {
        const { head } = state.plan.definition
        const output = decodeHead(head, raw.logits, raw.count)
        if (isOutput(output)) return [undefined, output]
        return [diagnostic('RUN_FAILED', `the ${head.kind} head decoded to a value outside its labels`), undefined]
      } catch (caught) {
        return [toRunError(caught), undefined]
      }
    },
    inspect: () => state.inspection,
  }
  states.set(model, state)
  return model
}

/** Which backend `auto` would choose, and the rule that chose it, without loading anything. */
export async function availability(options: AvailabilityOptions = {}): Promise<Availability> {
  try {
    return autoBackend(options.gpu)
  } catch {
    return autoBackend(undefined)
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
  return logitsOf(state, input)
}
