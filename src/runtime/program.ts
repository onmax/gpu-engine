// WebGPU device helpers: one explicit bind group layout, a pipeline per pass, ping-pong activations, one command
// encoder per run and one readback. Adapted from gpu-utils (MIT), see THIRD_PARTY_NOTICES.md.
//
// Browser-safe: no `node:` imports and no WebGPU globals. Usage flags are the WebGPU constants inlined as numbers,
// so importing this module works where `GPUBufferUsage` does not exist.

import type { WgslPass } from '../kit/ops.ts'
import { createBatcher, type Batcher, type BatchOptions, type Run } from './batch.ts'
import { scopedGpuWork } from './gpu-work.ts'

const MAP_READ = 0x0001
const COPY_SRC = 0x0004
const COPY_DST = 0x0008
const UNIFORM = 0x0040
const STORAGE = 0x0080
const MAP_MODE_READ = 0x0001
const SHADER_STAGE_COMPUTE = 0x4

/**
 * Runs submitted and not yet read back, per program. Each holds one readback buffer of `maxOutputLength` floats, which
 * the program keeps for later runs, so this also bounds the memory overlapping runs add. 16 is where throughput
 * levels off: 32 and 64 were no faster on apple metal-3 (Apple M4, Node; real browser: not run).
 */
export const MAX_RUNS_IN_FLIGHT = 16

export interface ProgramOptions {
  /** All parameters, uploaded once: binding 0 of every pass. */
  readonly weights: Float32Array
  /**
   * The passes of each op, in order. Op 0 reads the input buffer; op `k` reads the output of op `k - 1`.
   * Outputs alternate between two scratch buffers.
   */
  readonly ops: readonly (readonly WgslPass[])[]
  /** Elements the input buffer holds: `maxTokens * slots` rows or `maxTokens * inWidth` floats. */
  readonly inputLength: number
  /** Floats each scratch buffer and the temp buffer hold: `maxTokens * maxWidth`. */
  readonly scratchLength: number
  /** The most floats one run reads back, at most `scratchLength`: the length of each readback buffer. */
  readonly maxOutputLength: number
  /** Lets overlapping runs share a submit. Absent, each run has its own. */
  readonly batch?: BatchOptions
}

export interface Program {
  /**
   * Uploads the input and the token count, runs every pass in one command encoder and reads back the first
   * `outputLength` floats of the last op's output. Rejects on a validation error, and after `destroy`. Runs may
   * overlap: they share the input, params and scratch buffers, are submitted in call order, and each gets the result
   * it gets alone. At most `MAX_RUNS_IN_FLIGHT` are on the queue; later ones wait for a free place. With `batch`, short
   * runs of one tick share a submit.
   */
  run(input: Int32Array | Float32Array, n: number, outputLength: number): Promise<Float32Array>
  /** Frees the buffers once the runs already called have finished. The device stays usable. */
  destroy(): Promise<void>
}

/** Storage buffers must be non-empty and a multiple of 4 bytes; 16 also covers the uniform. */
function byteSize(elements: number): number {
  return Math.max(16, Math.ceil((elements * 4) / 16) * 16)
}

/**
 * Starts compiling the pass's pipeline off the event loop. The shader module is created inside a validation scope
 * that is popped before anything is awaited, so code sharing the device keeps its own scopes; the pipeline reports to
 * its own promise, or to that scope on a device without `createComputePipelineAsync`, which compiles it at the call.
 * Rejects with the pass label on a WGSL error or a pipeline error.
 */
function build(device: GPUDevice, layout: GPUPipelineLayout, pass: WgslPass): Promise<GPUComputePipeline> {
  device.pushErrorScope('validation')
  let module: GPUShaderModule
  let compiling: Promise<GPUComputePipeline>
  try {
    module = device.createShaderModule({ label: pass.label, code: pass.code })
    const descriptor = { label: pass.label, layout, compute: { module, entryPoint: 'main' } }
    const host: Partial<Pick<GPUDevice, 'createComputePipelineAsync'>> = device
    compiling =
      host.createComputePipelineAsync?.(descriptor) ?? Promise.resolve(device.createComputePipeline(descriptor))
  } catch (error) {
    device.popErrorScope().catch(() => undefined)
    throw error
  }
  const scoped = device.popErrorScope()
  const settle = async () => {
    // Every promise is awaited here, so a pipeline that fails next to a WGSL error is not an unhandled rejection.
    const [[pipeline], info, error] = await Promise.all([
      Promise.allSettled([compiling]),
      module.getCompilationInfo(),
      scoped,
    ])
    const errors = info.messages.filter((message) => message.type === 'error')
    if (errors.length > 0) {
      const text = errors.map((message) => `${message.lineNum}:${message.linePos} ${message.message}`).join('; ')
      throw new Error(`WGSL compile failed in '${pass.label}': ${text}`)
    }
    if (error) throw new Error(`pipeline '${pass.label}' failed validation: ${error.message}`)
    if (pipeline.status === 'rejected') {
      // A GPUPipelineError names its kind, `validation` or `internal`, in `reason`.
      const cause: unknown = pipeline.reason
      const kind = cause instanceof Error && 'reason' in cause ? ` ${String(cause.reason)}` : ''
      const message = cause instanceof Error ? cause.message : String(cause)
      throw new Error(`pipeline '${pass.label}' failed${kind}: ${message}`)
    }
    return pipeline.value
  }
  return settle()
}

/**
 * Compiles every pass against the fixed bindings of src/kit/ops.ts. Rejects with the pass label on a WGSL error, and
 * with the reason of `stopped` as soon as that rejects, without waiting for the compiles.
 */
export async function createProgram(
  device: GPUDevice,
  options: ProgramOptions,
  stopped?: Promise<never>,
): Promise<Program> {
  const { weights, ops, inputLength, scratchLength, maxOutputLength } = options
  if (ops.length === 0) throw new Error('a program needs at least one op')
  if (maxOutputLength > scratchLength) {
    throw new Error(`output of ${maxOutputLength} floats exceeds the scratch buffer of ${scratchLength}`)
  }

  const bindingTypes: readonly GPUBufferBindingType[] = [
    'read-only-storage',
    'uniform',
    'read-only-storage',
    'storage',
    'storage',
  ]
  const bindGroupLayout = device.createBindGroupLayout({
    label: 'gpu-engine bindings',
    // Params, input and output have dynamic offsets, for the batches that share the pipelines. A run alone passes zeros.
    entries: bindingTypes.map((type, binding) => ({
      binding,
      visibility: SHADER_STAGE_COMPUTE,
      buffer: { type, hasDynamicOffset: binding >= 1 && binding <= 3 },
    })),
  })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] })

  const buffer = (label: string, elements: number, usage: number) =>
    device.createBuffer({ label, size: byteSize(elements), usage })
  const weightBuffer = buffer('weights', weights.length, STORAGE | COPY_DST)
  const params = buffer('params', 4, UNIFORM | COPY_DST)
  const input = buffer('input', inputLength, STORAGE | COPY_DST)
  const scratchA = buffer('scratch a', scratchLength, STORAGE | COPY_SRC)
  const scratchB = buffer('scratch b', scratchLength, STORAGE | COPY_SRC)
  const temp = buffer('temp', scratchLength, STORAGE)
  const paramsData = new Uint32Array(2)
  // Readback buffers no run is using. A run takes one or creates it, and gives it back once it is unmapped.
  const idle: GPUBuffer[] = []
  const all = [weightBuffer, params, input, scratchA, scratchB, temp]
  let batcher: Batcher | undefined
  const free = () => {
    for (const item of [...idle, ...all]) item.destroy()
    batcher?.free()
  }
  if (weights.length > 0)
    device.queue.writeBuffer(weightBuffer, 0, weights.buffer, weights.byteOffset, weights.byteLength)

  // Op k writes scratch a when k is even and scratch b when odd, and reads what op k - 1 wrote (op 0 reads input).
  const outputOf = (k: number) => (k % 2 === 0 ? scratchA : scratchB)
  // Every compile starts before the first await, so every scope is pushed and popped in this synchronous part.
  const compiles: Promise<{
    readonly op: number
    readonly pass: WgslPass
    readonly pipeline: GPUComputePipeline
    readonly bindGroup: GPUBindGroup
  }>[] = []
  try {
    for (const [k, passes] of ops.entries()) {
      const bindGroup = device.createBindGroup({
        label: `op ${k}`,
        layout: bindGroupLayout,
        entries: [weightBuffer, params, k === 0 ? input : outputOf(k - 1), outputOf(k), temp].map((item, binding) => ({
          binding,
          resource: { buffer: item },
        })),
      })
      for (const pass of passes) {
        compiles.push(build(device, layout, pass).then((pipeline) => ({ op: k, pass, pipeline, bindGroup })))
      }
    }
  } catch (error) {
    void Promise.allSettled(compiles)
    free()
    throw error
  }
  // The first failing pass in plan order reports, whichever compile settles first.
  const allCompiles = Promise.allSettled(compiles)
  const compiled = await (stopped === undefined ? allCompiles : Promise.race([allCompiles, stopped])).catch(
    (error: unknown) => {
      free()
      throw error
    },
  )
  const failed = compiled.find((result) => result.status === 'rejected')
  if (failed !== undefined) {
    free()
    throw failed.reason
  }
  const steps = compiled.flatMap((result) => (result.status === 'fulfilled' ? [result.value] : []))
  const output = outputOf(ops.length - 1)
  if (options.batch !== undefined) batcher = createBatcher(device, bindGroupLayout, weightBuffer, steps, options.batch)

  /**
   * Submits one run and reads it back. Everything up to the first await is synchronous, so overlapping runs never
   * interleave their writes, passes and error scopes. The queue executes the writes and the submits in the order they
   * were issued, and `writeBuffer` copies its data at the call: each run's passes read its own input and params, and
   * its copy to the readback buffer happens before the next run overwrites the scratch buffers.
   */
  async function runOnce(data: Int32Array | Float32Array, n: number, outputLength: number): Promise<Float32Array> {
    let readback: GPUBuffer | undefined
    let submitted = false
    try {
      const { work, error } = scopedGpuWork(device, () => {
        paramsData.fill(n)
        device.queue.writeBuffer(params, 0, paramsData)
        if (data.length > 0) device.queue.writeBuffer(input, 0, data.buffer, data.byteOffset, data.byteLength)
        const target = idle.pop() ?? buffer('readback', maxOutputLength, MAP_READ | COPY_DST)
        readback = target
        const encoder = device.createCommandEncoder()
        const compute = encoder.beginComputePass()
        for (const step of steps) {
          const [x, y, z] = step.pass.dispatch(n, 1)
          if (x * y * z === 0) continue
          compute.setPipeline(step.pipeline)
          compute.setBindGroup(0, step.bindGroup, [0, 0, 0])
          compute.dispatchWorkgroups(x, y, z)
        }
        compute.end()
        if (outputLength > 0) encoder.copyBufferToBuffer(output, 0, target, 0, outputLength * 4)
        device.queue.submit([encoder.finish()])
        submitted = true
        // Maps this run's floats only: a browser may copy the whole mapped range between processes.
        return target.mapAsync(MAP_MODE_READ, 0, outputLength * 4).then(() => target)
      })
      const scopeError = await error
      if (submitted && scopeError) throw new Error(`run failed ${scopeError}`)
      const mapped = await work
      if (mapped.status === 'rejected') throw mapped.reason
      const result = new Float32Array(mapped.value.getMappedRange(0, outputLength * 4).slice(0))
      mapped.value.unmap()
      idle.push(mapped.value)
      return result
    } catch (cause) {
      // Destroy cancels a pending map without waiting for it. Only this run used the buffer; it never becomes idle.
      readback?.destroy()
      throw cause
    }
  }

  let inFlight = 0
  let batchesInFlight = 0
  // Runs without a place on the queue, in call order.
  const waiting: Run[] = []

  async function startOne({ input: data, n, outputLength, resolve, reject }: Run): Promise<void> {
    inFlight += 1
    await runOnce(data, n, outputLength).then(resolve, reject)
    inFlight -= 1
    startWaiting()
  }

  async function startBatch(batch: Batcher, runs: readonly Run[]): Promise<void> {
    inFlight += 1
    batchesInFlight += 1
    try {
      const outputs = await batch.submit(runs)
      for (const [k, logits] of outputs.entries()) runs[k]?.resolve(logits)
    } catch {
      // The batcher is off now, so each of these goes alone and reports what it reports alone.
      waiting.unshift(...runs)
    }
    inFlight -= 1
    batchesInFlight -= 1
    if (batch.off && batchesInFlight === 0) batch.free()
    startWaiting()
  }

  /** Fills the free places from the runs that wait, each with as many runs as fit in a batch. */
  function startWaiting(): void {
    while (waiting.length > 0 && inFlight < MAX_RUNS_IN_FLIGHT) {
      const count = batcher?.fit(waiting) ?? 1
      if (batcher !== undefined && count > 1) {
        void startBatch(batcher, waiting.splice(0, count))
      } else {
        const run = waiting.shift()
        if (run !== undefined) void startOne(run)
      }
    }
  }

  // The first run of a tick starts at once. The runs after it in that tick wait for its end, to share a submit.
  let gathering = false
  function enqueue(run: Run): void {
    waiting.push(run)
    if (gathering) return
    startWaiting()
    if (batcher === undefined || batcher.off) return
    gathering = true
    queueMicrotask(() => {
      gathering = false
      startWaiting()
    })
  }

  // One entry per run that has not settled, without its logits; `destroy` frees the buffers once all have.
  const pending = new Set<Promise<void>>()
  let destroyed: Promise<void> | undefined
  return {
    run(data, n, outputLength) {
      if (destroyed !== undefined) return Promise.reject(new Error('the program was destroyed'))
      if (data.length > inputLength) {
        return Promise.reject(new Error(`input has ${data.length} elements, the buffer holds ${inputLength}`))
      }
      if (outputLength > maxOutputLength) {
        const message = `output of ${outputLength} floats exceeds the readback buffer of ${maxOutputLength}`
        return Promise.reject(new Error(message))
      }
      const result = new Promise<Float32Array>((resolve, reject) => {
        enqueue({ input: data, n, outputLength, resolve, reject })
      })
      const forget = () => void pending.delete(settled)
      const settled: Promise<void> = result.then(forget, forget)
      pending.add(settled)
      return result
    },
    destroy() {
      destroyed ??= Promise.all(pending).then(() => free())
      return destroyed
    },
  }
}
