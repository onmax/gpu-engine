// The WebGPU backend (SPEC.md section 9). Owner: W1.
//
// The CPU featurizes the input (src/kit/featurize.ts, the one featurizer); the GPU receives the feature rows, runs
// every op's WGSL passes from the plan in one command encoder over two ping-pong scratch buffers, and one readback
// returns the logits. Decode stays on the CPU. The pipeline knows no op by name: it asks the op registry for each
// planned op's `wgsl`, so a layer or head with its own template runs without changes here.
//
// Browser-safe: no `node:` imports, and nothing touches WebGPU globals. The caller hands in the entry point.

import { diagnostic } from '../load-errors.ts'
import { headForwardOps } from '../heads/index.ts'
import { scoreWgsl } from '../heads/retrieve.ts'
import { forwardOps } from '../layers/index.ts'
import type { OpRegistry } from '../kit/forward.ts'
import type { ForwardOp, WgslPass, WgslIo } from '../kit/ops.ts'
import { kindOf } from '../kit/plan-core.ts'
import type { FeatureRows, ModelPlan, OpSpec, RunError, RunResult } from '../types.ts'
import { adapterName, infoName } from './adapter.ts'
import { scopedGpuWork } from './gpu-work.ts'
import { byteSize, createProgram, NoBuffersError, type BufferSizes, type Program } from './program.ts'
import type { EncodedTable } from './table.ts'

const defaultOps: OpRegistry = { layers: forwardOps, heads: headForwardOps }

/** Logits or an error, with the reason as a third element when the device could not make the buffers for the run. */
export type GpuRunResult =
  | readonly [undefined, Float32Array, undefined?]
  | readonly [RunError, undefined, noBuffers?: string]

export interface WebGpuBackend {
  /** Vendor, architecture and description of the adapter, for example `mesa llvmpipe`. */
  readonly adapter: string
  /**
   * The entry point the device came from, kept referenced while the model lives: Dawn in Node crashes when its
   * instance is collected. Absent on a device the caller passed, which its owner keeps alive.
   */
  readonly gpu?: GPU
  /**
   * Raw logits for featurized rows. Never throws: device loss and validation errors are `RUN_GPU_FAILED`. Runs
   * may overlap: they are submitted in call order and each gets the result it gets alone.
   */
  run(rows: FeatureRows): Promise<GpuRunResult>
  /**
   * Frees the buffers once the runs already called have finished, and destroys the device when the backend opened
   * it. Never rejects.
   */
  destroy(): Promise<void>
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function gpuFailed(message: string): RunResult<never> {
  return [diagnostic('RUN_GPU_FAILED', message), undefined]
}

function ignore(): void {}

interface DeviceLoss {
  error?: RunError
  /** Fails each load still compiling on the device. A load removes its entry when it settles. */
  readonly loads: Set<(error: Error) => void>
}

const deviceLosses = new WeakMap<GPUDevice, DeviceLoss>()

/** A pending loss promise must not retain models that used this device. */
function observeLoss(device: GPUDevice, name: string): DeviceLoss {
  const observed = deviceLosses.get(device)
  if (observed !== undefined) return observed
  const status: DeviceLoss = { loads: new Set() }
  const lost = (error: RunError) => {
    status.error = error
    for (const fail of status.loads) fail(new Error(error.message))
  }
  void Promise.resolve(device.lost)
    .then((info) => {
      return lost(diagnostic('RUN_GPU_FAILED', `the device on ${name} was lost (${info.reason}): ${info.message}`))
    })
    .catch((error: unknown) => {
      lost(diagnostic('RUN_GPU_FAILED', `the device loss signal on ${name} failed: ${messageOf(error)}`))
    })
  deviceLosses.set(device, status)
  return status
}

/** Runs `load` with a promise that rejects when the device is lost before the load settles. */
async function untilLost<T>(loss: DeviceLoss, load: (lost: Promise<never>) => Promise<T>): Promise<T> {
  if (loss.error) throw new Error(loss.error.message)
  let fail: (error: Error) => void = ignore
  const lost = new Promise<never>((_resolve, reject) => {
    fail = reject
  })
  // A load that throws before it waits on `lost` leaves the rejection to nobody.
  lost.catch(ignore)
  loss.loads.add(fail)
  try {
    return await load(lost)
  } finally {
    loss.loads.delete(fail)
  }
}

/** The forward op of a planned op, looked up by kind in the layer and head registries. */
function forwardOpOf(ops: OpRegistry, spec: OpSpec): ForwardOp {
  const byKind = new Map<string, ForwardOp>([...Object.entries(ops.layers), ...Object.entries(ops.heads)])
  const op = byKind.get(spec.kind)
  if (op === undefined) throw new Error(`no forward op for kind '${kindOf(spec)}'`)
  return op
}

/**
 * An op that runs after the model's own ops, reading the head's output, with parameters of its own that follow the
 * model's in binding 0. A retrieve model's score step is one: its parameters are the table's row vectors.
 */
export interface WgslTail {
  readonly weights: Float32Array
  readonly passes: readonly WgslPass[]
  /** Floats the tail writes, which the run reads back instead of the head's logits. */
  readonly outputs: number
}

/** Logits a run of `n` tokens reads back: one row per token, or one per input for the pooled and retrieve heads. */
function logitCount(plan: ModelPlan, n: number, tail: WgslTail | undefined): number {
  if (tail !== undefined) return tail.outputs
  const { kind } = plan.definition.head
  return kind === 'pooled' || kind === 'retrieve' ? plan.outWidth : n * plan.outWidth
}

/** A model with a longer `input.max` has smaller buffers for its short runs. */
const SHORT_TOKENS = 512
/** WebGPU default limits for storage buffer bindings (128 MiB) and buffers (256 MiB). */
const DEFAULT_MAX_STORAGE_BINDING = 134_217_728
const DEFAULT_MAX_BUFFER = 268_435_456

function maxWidthOf(plan: ModelPlan): number {
  return Math.max(...plan.ops.flatMap((op) => [op.inWidth, op.outWidth]))
}

/**
 * Buffer limits to request from `adapter` when the model needs a buffer past WebGPU's defaults. Returns undefined
 * when defaults suffice or the adapter exposes no higher limits.
 */
function requiredLimitsFor(
  adapter: GPUAdapter,
  plan: ModelPlan,
  weights: Float32Array,
  tail: WgslTail | undefined,
): Record<string, number> | undefined {
  const { limits }: Partial<Pick<GPUAdapter, 'limits'>> = adapter
  if (limits === undefined) return undefined
  const sizes = bufferSizes(plan, maxWidthOf(plan), tail)
  const needed = byteSize(
    Math.max(weights.length + (tail?.weights.length ?? 0), sizes.inputLength, sizes.scratchLength),
  )
  if (needed <= DEFAULT_MAX_STORAGE_BINDING) return undefined
  const required: Record<string, number> = {}
  const maxBuffer = limits.maxBufferSize
  if (needed > DEFAULT_MAX_BUFFER && Number.isFinite(maxBuffer) && maxBuffer > DEFAULT_MAX_BUFFER) {
    required.maxBufferSize = Math.min(needed, maxBuffer)
  }
  const maxStorage = limits.maxStorageBufferBindingSize
  if (Number.isFinite(maxStorage) && maxStorage > DEFAULT_MAX_STORAGE_BINDING) {
    const bufferCap =
      required.maxBufferSize ??
      (Number.isFinite(maxBuffer) ? Math.min(DEFAULT_MAX_BUFFER, maxBuffer) : DEFAULT_MAX_BUFFER)
    const binding = Math.min(needed, maxStorage, Math.floor(bufferCap / 4) * 4)
    if (binding > DEFAULT_MAX_STORAGE_BINDING) required.maxStorageBufferBindingSize = binding
  }
  return Object.keys(required).length > 0 ? required : undefined
}

/** The buffers of the model's longest run, and the smaller sets for shorter ones, smallest first (SPEC.md section 9). */
function bufferSizes(plan: ModelPlan, maxWidth: number, tail: WgslTail | undefined) {
  const rows = tail?.outputs ?? 0
  const sizesOf = (tokens: number): BufferSizes => ({
    inputLength: tokens * plan.slots,
    scratchLength: Math.max(tokens * maxWidth, rows),
    maxOutputLength: logitCount(plan, tokens, tail),
  })
  const short: BufferSizes[] = []
  let tokens = plan.maxTokens
  while (tokens > SHORT_TOKENS) {
    tokens = Math.ceil(tokens / 8)
    if (tokens * maxWidth < rows) break
    short.unshift(sizesOf(tokens))
  }
  return { ...sizesOf(plan.maxTokens), short }
}

/** The name of the adapter a device came from, from `device.adapterInfo`. */
function deviceAdapterName(device: GPUDevice): string {
  return infoName(device.adapterInfo)
}

/** The multiply-adds of a run by its tokens. The program keeps this function, so it must not see the weights. */
function macsOf(plan: ModelPlan, tail: WgslTail | undefined): (n: number) => number {
  return (n) => plan.macsPerToken * n + (tail?.weights.length ?? 0)
}

/**
 * Compiles the plan inside error scopes so GPU errors fail startup without leaking into caller scopes.
 */
async function compileModel(
  device: GPUDevice,
  plan: ModelPlan,
  weights: Float32Array,
  ops: OpRegistry,
  tail: WgslTail | undefined,
  lost: Promise<never>,
): Promise<Program> {
  const maxWidth = maxWidthOf(plan)
  const io: WgslIo = { maxTokens: plan.maxTokens, maxWidth }
  const passes: (readonly WgslPass[])[] = plan.ops.map((op) => forwardOpOf(ops, op.spec).wgsl(op, io))
  if (tail !== undefined) passes.push(tail.passes)
  const scoped = scopedGpuWork(device, () =>
    createProgram(
      device,
      {
        weights,
        ...(tail === undefined ? {} : { tailWeights: tail.weights }),
        ops: passes,
        ...bufferSizes(plan, maxWidth, tail),
        batch: { inputWidth: plan.slots, maxWidth },
        macs: macsOf(plan, tail),
      },
      lost,
    ),
  )
  const work = await scoped.work
  if (work.status === 'rejected') throw work.reason
  const error = await scoped.error
  if (error) {
    await work.value.destroy()
    throw new Error(`the model pipeline failed ${error}`)
  }
  return work.value
}

/**
 * Opens a device on `gpu` and compiles the model: `RUN_BACKEND_UNAVAILABLE` when the entry point finds no adapter,
 * `RUN_GPU_FAILED` when the device or a pipeline fails. Never throws. `ops` defaults to the shipped registries;
 * tests inject ops. `tail` runs after the model's ops (a retrieve model's score step).
 */
export async function createWebGpuBackend(
  gpu: GPU,
  plan: ModelPlan,
  weights: Float32Array,
  ops: OpRegistry = defaultOps,
  tail?: WgslTail,
): Promise<RunResult<WebGpuBackend>> {
  let adapter: GPUAdapter | null
  try {
    adapter = await gpu.requestAdapter()
  } catch (error) {
    return [diagnostic('RUN_BACKEND_UNAVAILABLE', `requestAdapter failed: ${messageOf(error)}`), undefined]
  }
  if (!adapter) {
    return [diagnostic('RUN_BACKEND_UNAVAILABLE', 'the WebGPU entry point found no adapter'), undefined]
  }
  return createWebGpuBackendFrom(adapter, gpu, plan, weights, ops, tail)
}

/** Opens a device on an adapter already found on `gpu` and compiles the model. Never throws. */
async function createWebGpuBackendFrom(
  adapter: GPUAdapter,
  gpu: GPU,
  plan: ModelPlan,
  weights: Float32Array,
  ops: OpRegistry = defaultOps,
  tail?: WgslTail,
): Promise<RunResult<WebGpuBackend>> {
  let device: GPUDevice
  let name: string
  try {
    name = adapterName(adapter)
    const requiredLimits = requiredLimitsFor(adapter, plan, weights, tail)
    device =
      requiredLimits === undefined ? await adapter.requestDevice() : await adapter.requestDevice({ requiredLimits })
  } catch (error) {
    return gpuFailed(`WebGPU setup failed: ${messageOf(error)}`)
  }
  return openOn(device, { name, gpu }, plan, weights, ops, tail)
}

/**
 * Compiles the model on a device the caller opened and owns: `RUN_GPU_FAILED` when a pipeline fails. The backend
 * never destroys that device, also when it fails to start. Never throws.
 */
export async function createWebGpuBackendOn(
  device: GPUDevice,
  plan: ModelPlan,
  weights: Float32Array,
  ops: OpRegistry = defaultOps,
  tail?: WgslTail,
): Promise<RunResult<WebGpuBackend>> {
  let name: string
  try {
    name = deviceAdapterName(device)
  } catch (error) {
    return gpuFailed(`WebGPU setup failed: ${messageOf(error)}`)
  }
  return openOn(device, { name }, plan, weights, ops, tail)
}

export type WebGpuTarget =
  | { readonly kind: 'device'; readonly device: GPUDevice }
  | { readonly kind: 'entry'; readonly entry: GPU }
  | { readonly kind: 'adapter'; readonly adapter: GPUAdapter; readonly entry: GPU }

const ON_DEVICE = 'the device passed as `device`'

/** Opens WebGPU on the target (with a retrieve model's score tail when present). Loaded lazily by `load.ts`. */
export async function openWebGpuTarget(
  target: WebGpuTarget,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: EncodedTable | undefined,
): Promise<RunResult<{ readonly backend: WebGpuBackend; readonly where: string }>> {
  const tail: WgslTail | undefined =
    table === undefined
      ? undefined
      : { weights: table.vectors, passes: scoreWgsl(table.size, table.rows, weights.length), outputs: table.rows }
  const open = (): Promise<RunResult<WebGpuBackend>> => {
    if (target.kind === 'device') return createWebGpuBackendOn(target.device, modelPlan, weights, undefined, tail)
    if (target.kind === 'entry') return createWebGpuBackend(target.entry, modelPlan, weights, undefined, tail)
    return createWebGpuBackendFrom(target.adapter, target.entry, modelPlan, weights, undefined, tail)
  }
  const [error, backend] = await open()
  if (error) return [error, undefined]
  const where = target.kind === 'device' ? `${ON_DEVICE}, on ${backend.adapter}` : backend.adapter
  return [undefined, { backend, where }]
}

/** The entry point is set when the backend opened the device from it. */
interface DeviceOwner {
  readonly name: string
  readonly gpu?: GPU
}

/** The backend of a compiled model. Apart from `openOn`, whose closures see the weights, so they can be collected. */
function backendOf(
  program: Program,
  device: GPUDevice,
  loss: DeviceLoss,
  { name, gpu }: DeviceOwner,
  plan: ModelPlan,
  tail: WgslTail | undefined,
): WebGpuBackend {
  let destroyed: Promise<void> | undefined
  const release = async () => {
    await program.destroy()
    if (gpu !== undefined) device.destroy()
  }
  return {
    adapter: name,
    ...(gpu === undefined ? {} : { gpu }),
    async run(rows) {
      if (loss.error) return [loss.error, undefined]
      try {
        const logits = await program.run(rows.rows, rows.count, logitCount(plan, rows.count, tail))
        return loss.error ? [loss.error, undefined] : [undefined, logits]
      } catch (error) {
        if (loss.error) return [loss.error, undefined]
        const failure = diagnostic('RUN_GPU_FAILED', `on ${name}: ${messageOf(error)}`)
        return error instanceof NoBuffersError ? [failure, undefined, error.message] : [failure, undefined]
      }
    },
    destroy() {
      destroyed ??= release()
      return destroyed
    },
  }
}

/**
 * Compiles the model on `device`. `owner.gpu` is set when the backend opened the device from that entry point, and
 * then `destroy()` and a failed start destroy it; without it the device belongs to the caller.
 */
async function openOn(
  device: GPUDevice,
  owner: DeviceOwner,
  plan: ModelPlan,
  weights: Float32Array,
  ops: OpRegistry,
  tail: WgslTail | undefined,
): Promise<RunResult<WebGpuBackend>> {
  const { name, gpu } = owner
  const owned = gpu !== undefined
  try {
    const loss = observeLoss(device, name)
    const program = await untilLost(loss, (lost) => compileModel(device, plan, weights, ops, tail, lost))
    if (loss.error) {
      await program.destroy()
      throw new Error(loss.error.message)
    }
    return [undefined, backendOf(program, device, loss, owner, plan, tail)]
  } catch (error) {
    if (owned) device.destroy()
    return gpuFailed(`WebGPU setup failed: ${messageOf(error)}`)
  }
}
