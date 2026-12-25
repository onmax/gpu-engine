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
import { kindOf } from '../kit/plan.ts'
import type { FeatureRows, ModelPlan, OpSpec, RunError, RunResult } from '../types.ts'
import { createProgram, scopedGpuWork, type Program } from './program.ts'
import type { EncodedTable } from './table.ts'

const defaultOps: OpRegistry = { layers: forwardOps, heads: headForwardOps }

export interface WebGpuBackend {
  /** Vendor, architecture and description of the adapter, for example `mesa llvmpipe`. */
  readonly adapter: string
  /**
   * The entry point the device came from, kept referenced while the model lives: Dawn in Node crashes when its
   * instance is collected. Absent on a device the caller passed, which its owner keeps alive.
   */
  readonly gpu?: GPU
  /**
   * Raw logits for featurized rows. Never throws: device loss and validation errors are `RUN_GPU_FAILED`. Runs go
   * one at a time, in call order.
   */
  run(rows: FeatureRows): Promise<RunResult<Float32Array>>
  /**
   * A backend on the same device whose score step holds `table`. It takes this backend's place: this one's buffers are
   * freed once the runs already called have finished, and then it resolves. On an error, `RUN_GPU_FAILED`, this
   * backend keeps running. Never throws.
   */
  replaceTable(table: EncodedTable): Promise<RunResult<WebGpuBackend>>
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

interface DeviceLoss {
  error?: RunError
}

const deviceLosses = new WeakMap<GPUDevice, DeviceLoss>()

/** A pending loss promise must not retain models that used this device. */
function observeLoss(device: GPUDevice, name: string): DeviceLoss {
  const observed = deviceLosses.get(device)
  if (observed !== undefined) return observed
  const status: DeviceLoss = {}
  void Promise.resolve(device.lost)
    .then((info) => {
      status.error = diagnostic('RUN_GPU_FAILED', `the device on ${name} was lost (${info.reason}): ${info.message}`)
      return status.error
    })
    .catch((error: unknown) => {
      status.error = diagnostic('RUN_GPU_FAILED', `the device loss signal on ${name} failed: ${messageOf(error)}`)
    })
  deviceLosses.set(device, status)
  return status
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

/** Vendor, architecture and description from adapter info, or `unnamed adapter` without it, as in some browsers. */
function infoName(info: Partial<GPUAdapterInfo> | undefined | null): string {
  if (info === undefined || info === null) return 'unnamed adapter'
  return [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'unnamed adapter'
}

/** The name of an adapter, from `adapter.info`. */
export function adapterName(adapter: { readonly info?: Partial<GPUAdapterInfo> | null }): string {
  return infoName(adapter.info)
}

/** The name of the adapter a device came from, from `device.adapterInfo`. */
function deviceAdapterName(device: GPUDevice): string {
  return infoName(device.adapterInfo)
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
): Promise<Program> {
  const maxWidth = Math.max(...plan.ops.flatMap((op) => [op.inWidth, op.outWidth]))
  const io: WgslIo = { maxTokens: plan.maxTokens, maxWidth }
  const passes: (readonly WgslPass[])[] = plan.ops.map((op) => forwardOpOf(ops, op.spec).wgsl(op, io))
  let all = weights
  if (tail !== undefined) {
    passes.push(tail.passes)
    all = new Float32Array(weights.length + tail.weights.length)
    all.set(weights)
    all.set(tail.weights, weights.length)
  }
  const scoped = scopedGpuWork(device, () =>
    createProgram(device, {
      weights: all,
      ops: passes,
      inputLength: plan.maxTokens * plan.slots,
      scratchLength: Math.max(plan.maxTokens * maxWidth, tail?.outputs ?? 0),
    }),
  )
  const [work, error] = await Promise.all([scoped.work, scoped.error])
  if (work.status === 'rejected') throw work.reason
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
  let device: GPUDevice
  let name: string
  try {
    name = adapterName(adapter)
    device = await adapter.requestDevice()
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

/** The score step over a table whose row vectors start after `tableOffset` weights. */
function scoreTail(table: EncodedTable, tableOffset: number): WgslTail {
  return { weights: table.vectors, passes: scoreWgsl(table.size, table.rows, tableOffset), outputs: table.rows }
}

const ON_DEVICE = 'the device passed as `device`'

/** Opens WebGPU on the target (with a retrieve model's score tail when present). Loaded lazily by `load.ts`. */
export async function openWebGpuTarget(
  target: WebGpuTarget,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: EncodedTable | undefined,
): Promise<RunResult<{ readonly backend: WebGpuBackend; readonly where: string }>> {
  const tail = table === undefined ? undefined : scoreTail(table, weights.length)
  const [error, backend] =
    target.kind === 'device'
      ? await createWebGpuBackendOn(target.device, modelPlan, weights, undefined, tail)
      : await createWebGpuBackend(target.entry, modelPlan, weights, undefined, tail)
  if (error) return [error, undefined]
  const where = target.kind === 'device' ? `${ON_DEVICE}, on ${backend.adapter}` : backend.adapter
  return [undefined, { backend, where }]
}

/**
 * Compiles the model on `device`. `owner.gpu` is set when the backend opened the device from that entry point, and
 * then `destroy()` and a failed start destroy it; without it the device belongs to the caller.
 */
async function openOn(
  device: GPUDevice,
  owner: { readonly name: string; readonly gpu?: GPU },
  plan: ModelPlan,
  weights: Float32Array,
  ops: OpRegistry,
  tail: WgslTail | undefined,
): Promise<RunResult<WebGpuBackend>> {
  const { name, gpu } = owner
  const owned = gpu !== undefined
  try {
    const loss = observeLoss(device, name)
    const compile = async (withTail: WgslTail | undefined): Promise<Program> => {
      const program = await compileModel(device, plan, weights, ops, withTail)
      if (loss.error) {
        await program.destroy()
        throw new Error(loss.error.message)
      }
      return program
    }
    const failedOn = (error: unknown): RunError =>
      loss.error ?? diagnostic('RUN_GPU_FAILED', `on ${name}: ${messageOf(error)}`)
    const backendOf = (program: Program, withTail: WgslTail | undefined): WebGpuBackend => {
      let destroyed: Promise<void> | undefined
      const release = async () => {
        await program.destroy()
        if (owned) device.destroy()
      }
      return {
        adapter: name,
        ...(gpu === undefined ? {} : { gpu }),
        async run(rows) {
          if (loss.error) return [loss.error, undefined]
          try {
            const logits = await program.run(rows.rows, rows.count, logitCount(plan, rows.count, withTail))
            return loss.error ? [loss.error, undefined] : [undefined, logits]
          } catch (error) {
            return [failedOn(error), undefined]
          }
        },
        async replaceTable(table) {
          if (loss.error) return [loss.error, undefined]
          try {
            const next = scoreTail(table, weights.length)
            const replacement = await compile(next)
            await program.destroy()
            // The device can be lost while the runs called before finish. The old table stays then, for `auto` CPU runs.
            if (loss.error) {
              await replacement.destroy()
              return [loss.error, undefined]
            }
            return [undefined, backendOf(replacement, next)]
          } catch (error) {
            return [failedOn(error), undefined]
          }
        },
        destroy() {
          destroyed ??= release()
          return destroyed
        },
      }
    }
    return [undefined, backendOf(await compile(tail), tail)]
  } catch (error) {
    if (owned) device.destroy()
    return gpuFailed(`WebGPU setup failed: ${messageOf(error)}`)
  }
}
