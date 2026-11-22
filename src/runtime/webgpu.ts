// The WebGPU backend (SPEC.md section 9). Owner: W1.
//
// The CPU featurizes the input (src/kit/featurize.ts, the one featurizer); the GPU receives the feature rows, runs
// every op's WGSL passes from the plan in one command encoder over two ping-pong scratch buffers, and one readback
// returns the logits. Decode stays on the CPU. The pipeline knows no op by name: it asks the op registry for each
// planned op's `wgsl`, so a layer or head with its own template runs without changes here.
//
// Browser-safe: no `node:` imports, and nothing touches WebGPU globals. The caller hands in the entry point.

import { diagnostic } from '../runtime-errors.ts'
import { defaultOps, type OpRegistry } from '../kit/forward.ts'
import type { ForwardOp, WgslPass, WgslIo } from '../kit/ops.ts'
import { kindOf } from '../kit/plan.ts'
import type { FeatureRows, ModelPlan, OpSpec, RunError, RunResult } from '../types.ts'
import { createProgram, type Program } from './program.ts'

export interface WebGpuBackend {
  /** Vendor, architecture and description of the adapter, for example `mesa llvmpipe`. */
  readonly adapter: string
  /** The entry point, kept referenced while the model lives: Dawn in Node crashes when its instance is collected. */
  readonly gpu: GPU
  /**
   * Raw logits for featurized rows. Never throws: device loss and validation errors are `RUN_GPU_FAILED`. Runs go
   * one at a time, in call order.
   */
  run(rows: FeatureRows): Promise<RunResult<Float32Array>>
  /** Frees the buffers and destroys the device once the runs already called have finished. Never rejects. */
  destroy(): Promise<void>
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function gpuFailed(message: string): RunResult<never> {
  return [diagnostic('RUN_GPU_FAILED', message), undefined]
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

/** Vendor, architecture and description of the adapter, or `unnamed adapter` when it has no `info`, as some browsers. */
export function adapterName(adapter: GPUAdapter): string {
  const info: Partial<GPUAdapterInfo> | undefined = adapter.info
  if (info === undefined || info === null) return 'unnamed adapter'
  return [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'unnamed adapter'
}

/** Compiles the plan inside validation and out-of-memory error scopes, so a bad buffer or bind group fails here. */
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
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  let program: Program | undefined
  let failure: unknown
  try {
    program = await createProgram(device, {
      weights: all,
      ops: passes,
      inputLength: plan.maxTokens * plan.slots,
      scratchLength: Math.max(plan.maxTokens * maxWidth, tail?.outputs ?? 0),
    })
  } catch (error) {
    failure = error
  }
  const validation = await device.popErrorScope()
  const memory = await device.popErrorScope()
  const scoped = validation ?? memory
  if (failure !== undefined) throw failure
  if (program === undefined || scoped) {
    await program?.destroy()
    throw new Error(`the model pipeline failed validation: ${scoped?.message ?? 'no program'}`)
  }
  return program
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
  let device: GPUDevice | undefined
  try {
    const name = adapterName(adapter)
    device = await adapter.requestDevice()
    let lost: RunError | undefined
    const lostDevice = device.lost
    const watchLoss = async () => {
      const info = await lostDevice
      lost = diagnostic('RUN_GPU_FAILED', `the device on ${name} was lost (${info.reason}): ${info.message}`)
    }
    void watchLoss()
    const program = await compileModel(device, plan, weights, ops, tail)
    const opened = device
    let destroyed: Promise<void> | undefined
    const backend: WebGpuBackend = {
      adapter: name,
      gpu,
      async run(rows) {
        if (lost) return [lost, undefined]
        try {
          const logits = await program.run(rows.rows, rows.count, logitCount(plan, rows.count, tail))
          return [undefined, logits]
        } catch (error) {
          return [lost ?? diagnostic('RUN_GPU_FAILED', `on ${name}: ${messageOf(error)}`), undefined]
        }
      },
      destroy() {
        destroyed ??= program.destroy().then(() => opened.destroy())
        return destroyed
      },
    }
    return [undefined, backend]
  } catch (error) {
    device?.destroy()
    return gpuFailed(`WebGPU setup failed: ${messageOf(error)}`)
  }
}
