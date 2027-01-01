// WebGPU device helpers: one explicit bind group layout, a pipeline per pass, ping-pong activations, one command
// encoder per run and one readback. Adapted from gpu-utils (MIT), see THIRD_PARTY_NOTICES.md.
//
// Browser-safe: no `node:` imports and no WebGPU globals. Usage flags are the WebGPU constants inlined as numbers,
// so importing this module works where `GPUBufferUsage` does not exist.

import type { WgslPass } from '../kit/ops.ts'
import { createBatcher, dispatch, type Batcher, type BatchOptions, type Run } from './batch.ts'
import { scopedGpuWork } from './gpu-work.ts'

const MAP_READ = 0x0001
const COPY_SRC = 0x0004
const COPY_DST = 0x0008
const UNIFORM = 0x0040
const STORAGE = 0x0080
const MAP_MODE_READ = 0x0001
const SHADER_STAGE_COMPUTE = 0x4

/**
 * Submits not yet read back, per program, each one run or one batch. A run alone holds one readback buffer of its set,
 * which the program keeps for later runs, so this also bounds the memory overlapping runs add. 16 is where throughput
 * levels off: 32 and 64 were no faster on apple metal-3 (Apple M4, Node; real browser: not run).
 */
export const MAX_RUNS_IN_FLIGHT = 16

/**
 * Multiply-adds in flight across queued submits of a program. Bounds how much compute a burst of long runs can stack
 * on a shared GPU queue (avoiding render-frame stalls and excess readback buffers) while always allowing one submit.
 */
export const MAX_IN_FLIGHT_MACS = 150_000_000

/** What one set of buffers holds, for runs of up to `maxTokens` tokens. */
export interface BufferSizes {
  /** Elements the input buffer holds: `maxTokens * slots` rows or `maxTokens * inWidth` floats. */
  readonly inputLength: number
  /** Floats each scratch buffer and the temp buffer hold: `maxTokens * maxWidth`. */
  readonly scratchLength: number
  /** The most floats one run reads back, at most `scratchLength`: the length of each readback buffer. */
  readonly maxOutputLength: number
}

/** The sizes are those of the longest run. */
export interface ProgramOptions extends BufferSizes {
  /** All parameters, uploaded once: binding 0 of every pass. */
  readonly weights: Float32Array
  /** Parameters appended after `weights` in binding 0 (a retrieve table's row vectors), uploaded without copying. */
  readonly tailWeights?: Float32Array
  /**
   * The passes of each op, in order. Op 0 reads the input buffer; op `k` reads the output of op `k - 1`.
   * Outputs alternate between two scratch buffers.
   */
  readonly ops: readonly (readonly WgslPass[])[]
  /**
   * Smaller sets for shorter runs, smallest first. A run uses the first set that holds its input and its output, so
   * the scratch buffers of a set must hold every activation of such a run. The load makes the first set, runs the rest.
   */
  readonly short?: readonly BufferSizes[]
  /** Lets overlapping runs share a submit. Absent, each run has its own. */
  readonly batch?: BatchOptions
  /** Multiply-adds of one run of `n` tokens, capped across submits in flight by `MAX_IN_FLIGHT_MACS`. */
  readonly macs?: (n: number) => number
}

export interface Program {
  /**
   * Uploads the input and the token count, runs every pass in one command encoder and reads back the first
   * `outputLength` floats of the last op's output. Rejects on a validation error, and after `destroy`. Runs may
   * overlap: those of one set share its input and scratch buffers, are submitted in call order, and each gets the result
   * it gets alone. At most `MAX_RUNS_IN_FLIGHT` submits (and at most `MAX_IN_FLIGHT_MACS` multiply-adds when `macs` is
   * given, always allowing one submit) are on the queue; later ones wait in call order. With `batch`, short runs of one
   * tick share a submit.
   */
  run(input: Int32Array | Float32Array, n: number, outputLength: number): Promise<Float32Array>
  /** Frees the buffers once the runs already called have finished. The device stays usable. */
  destroy(): Promise<void>
}

/** A run failed because the device could not make its buffers. */
export class NoBuffersError extends Error {}

/** The buffers of the runs that fit `sizes`. */
interface BufferSet {
  readonly sizes: BufferSizes
  /** Whether the device has reported that it made the set. */
  ready: boolean
  /** Input, scratch, temp and the first readback buffer. */
  readonly buffers: readonly GPUBuffer[]
  readonly input: GPUBuffer
  readonly output: GPUBuffer
  /** By op. */
  readonly bindGroups: readonly GPUBindGroup[]
  /** Readback buffers no run is using. A run takes one or creates it, and gives it back once it is unmapped. */
  readonly idle: GPUBuffer[]
}

/** Storage buffers must be non-empty and a multiple of 4 bytes; 16 also covers the uniform. */
export function byteSize(elements: number): number {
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
  const { weights, tailWeights, ops, inputLength, scratchLength, maxOutputLength, short = [], macs } = options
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
  const weightBuffer = buffer('weights', weights.length + (tailWeights?.length ?? 0), STORAGE | COPY_DST)
  const params = buffer('params', 4, UNIFORM | COPY_DST)
  const paramsData = new Uint32Array(2)
  const sets = new Map<BufferSizes, BufferSet>()
  let batcher: Batcher | undefined
  /** Frees a set. The queue still finishes what was submitted on it, and no later run finds it. */
  const drop = (set: BufferSet) => {
    sets.delete(set.sizes)
    for (const item of new Set([...set.idle, ...set.buffers])) item.destroy()
  }
  const free = () => {
    for (const set of sets.values()) drop(set)
    weightBuffer.destroy()
    params.destroy()
    batcher?.free()
  }

  // Only batches bind a separate output. A single run reads back the last scratch buffer.
  function bind(
    uniform: GPUBuffer,
    input: GPUBufferBinding,
    a: GPUBuffer,
    b: GPUBuffer,
    temp: GPUBuffer,
    output?: GPUBufferBinding,
  ) {
    const scratch = (k: number) => ({ buffer: k % 2 === 0 ? a : b })
    return ops.map((_, k) => {
      const from = k === 0 ? input : scratch(k - 1)
      const to = output && k === ops.length - 1 ? output : scratch(k)
      const resources = [{ buffer: weightBuffer }, { buffer: uniform, size: 16 }, from, to, { buffer: temp }]
      return device.createBindGroup({
        label: output ? `batch op ${k}` : `op ${k}`,
        layout: bindGroupLayout,
        entries: resources.map((resource, binding) => ({ binding, resource })),
      })
    })
  }

  function createSet(sizes: BufferSizes): BufferSet {
    const buffers: GPUBuffer[] = []
    const add = (label: string, elements: number, usage: number) => {
      const created = buffer(label, elements, usage)
      buffers.push(created)
      return created
    }
    try {
      const input = add('input', sizes.inputLength, STORAGE | COPY_DST)
      const scratchA = add('scratch a', sizes.scratchLength, STORAGE | COPY_SRC)
      const scratchB = add('scratch b', sizes.scratchLength, STORAGE | COPY_SRC)
      const temp = add('temp', sizes.scratchLength, STORAGE)
      const bindGroups = bind(params, { buffer: input }, scratchA, scratchB, temp)
      const idle = [add('readback', sizes.maxOutputLength, MAP_READ | COPY_DST)]
      const set = {
        sizes,
        ready: false,
        buffers,
        input,
        output: ops.length % 2 ? scratchA : scratchB,
        bindGroups,
        idle,
      }
      sets.set(sizes, set)
      return set
    } catch (error) {
      for (const item of buffers) item.destroy()
      throw error
    }
  }

  // On a device that cannot hold the longest run, its set is the only one, so the load makes it and fails.
  const { limits }: Partial<Pick<GPUDevice, 'limits'>> = device
  const largest = byteSize(Math.max(inputLength, scratchLength))
  const fits = limits !== undefined && largest <= limits.maxBufferSize && largest <= limits.maxStorageBufferBindingSize
  // Not `options`, which a closure would keep in memory with the weights.
  const longest: BufferSizes = { inputLength, scratchLength, maxOutputLength }
  const allSizes: readonly BufferSizes[] = fits ? [...short, longest] : [longest]
  const sizesFor = ({ input, outputLength }: Run) =>
    allSizes.find((sizes) => input.length <= sizes.inputLength && outputLength <= sizes.maxOutputLength) ?? longest
  /** The sets tried so far, each with the error of one that has failed. */
  const tried = new Map<BufferSizes, Promise<NoBuffersError | undefined>>()
  if (weights.length > 0)
    device.queue.writeBuffer(weightBuffer, 0, weights.buffer, weights.byteOffset, weights.byteLength)
  if (tailWeights) {
    // Smaller writes reduce first-run latency for large tables on Apple Metal.
    const chunk = 4 * 1024 * 1024
    for (let offset = 0; offset < tailWeights.byteLength; offset += chunk) {
      device.queue.writeBuffer(
        weightBuffer,
        weights.byteLength + offset,
        tailWeights.buffer,
        tailWeights.byteOffset + offset,
        Math.min(chunk, tailWeights.byteLength - offset),
      )
    }
  }

  // Every compile starts before the first await, so every scope is pushed and popped in this synchronous part.
  const compiles: Promise<{
    readonly op: number
    readonly pass: WgslPass
    readonly pipeline: GPUComputePipeline
  }>[] = []
  try {
    // The scopes of the load report on this set.
    const first = createSet(allSizes[0] ?? longest)
    first.ready = true
    tried.set(first.sizes, Promise.resolve(undefined))
    for (const [op, passes] of ops.entries()) {
      for (const pass of passes) {
        compiles.push(build(device, layout, pass).then((pipeline) => ({ op, pass, pipeline })))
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
  if (options.batch !== undefined) batcher = createBatcher(device, bind, steps, options.batch)

  /** Gives up on a set and the larger ones not made yet: runs that need them get this error, without GPU work. */
  function refuse(sizes: BufferSizes, reason: string): NoBuffersError {
    const error = new NoBuffersError(`no buffers for the run: ${reason}`)
    const set = sets.get(sizes)
    if (set) drop(set)
    for (const other of allSizes)
      if (other === sizes || (other.inputLength > sizes.inputLength && !tried.has(other)))
        tried.set(other, Promise.resolve(error))
    return error
  }

  /** Makes buffers in error scopes of their own, which tell them from the run. Resolves to why it failed. */
  async function make(create: () => unknown): Promise<string | undefined> {
    const { work, error } = scopedGpuWork(device, create)
    const [made, scopeError] = await Promise.all([work, error])
    return scopeError ?? (made.status === 'rejected' ? String(made.reason) : undefined)
  }

  async function makeSet(sizes: BufferSizes): Promise<NoBuffersError | undefined> {
    let set: BufferSet | undefined
    const reason = await make(() => (set = createSet(sizes)))
    if (reason !== undefined) return refuse(sizes, reason)
    if (set) set.ready = true
    return undefined
  }

  /**
   * Submits one run and reads it back. Everything up to the first await is synchronous, so overlapping runs never
   * interleave their writes, passes and error scopes. The queue executes the writes and the submits in the order they
   * were issued, and `writeBuffer` copies its data at the call: each run's passes read its own input and params, and
   * its copy to the readback buffer happens before the next run overwrites the scratch buffers. Resolves to undefined
   * when there was no memory for one more readback buffer, and the run must go again.
   */
  async function runOnce(run: Run): Promise<Float32Array | undefined> {
    const { input: data, n, outputLength } = run
    const fit = sizesFor(run)
    if (!tried.has(fit)) tried.set(fit, makeSet(fit))
    const set = sets.get(fit)
    let readback = set?.idle.pop()
    let noReadback: Promise<string | undefined> | undefined
    if (set && !readback) {
      noReadback = make(() => (readback = buffer('readback', fit.maxOutputLength, MAP_READ | COPY_DST)))
    }
    let submitted = false
    try {
      const { work, error } = scopedGpuWork(device, () => {
        const target = readback
        if (!set || !target) throw new NoBuffersError()
        const { input, output, bindGroups } = set
        paramsData.fill(n)
        device.queue.writeBuffer(params, 0, paramsData)
        if (data.length > 0) device.queue.writeBuffer(input, 0, data.buffer, data.byteOffset, data.byteLength)
        const encoder = device.createCommandEncoder()
        const compute = encoder.beginComputePass()
        dispatch(compute, steps, bindGroups, n, 1, 0, 0, 0)
        compute.end()
        if (outputLength > 0) encoder.copyBufferToBuffer(output, 0, target, 0, outputLength * 4)
        device.queue.submit([encoder.finish()])
        submitted = true
        // Maps this run's floats only: a browser may copy the whole mapped range between processes.
        return target.mapAsync(MAP_MODE_READ, 0, outputLength * 4).then(() => target)
      })
      const scopeError = await error
      const unmade = await tried.get(fit)
      if (unmade) throw unmade
      const reason = await noReadback
      if (reason !== undefined) {
        // Alone, a run has the first readback buffer of its set, so it goes again once the others are done.
        places = 1
        if (inFlight === 1 && set?.idle.length === 0) throw refuse(fit, reason)
        readback?.destroy()
        return undefined
      }
      if (submitted && scopeError) throw new Error(`run failed ${scopeError}`)
      const mapped = await work
      if (mapped.status === 'rejected') throw mapped.reason
      const result = new Float32Array(mapped.value.getMappedRange(0, outputLength * 4).slice(0))
      mapped.value.unmap()
      set?.idle.push(mapped.value)
      return result
    } catch (cause) {
      // Destroy cancels a pending map without waiting for it. Only this run used the buffer; it never becomes idle.
      readback?.destroy()
      throw cause
    }
  }

  let inFlight = 0
  let inFlightWork = 0
  let places = MAX_RUNS_IN_FLIGHT
  // Runs without a place on the queue, in call order.
  const waiting: Run[] = []

  /** Takes a place on the queue for the runs, which share a submit when there is more than one. */
  async function start(runs: readonly Run[], cost: number): Promise<void> {
    inFlight += 1
    inFlightWork += cost
    if (batcher !== undefined && runs.length > 1) {
      // No batch starts after one that failed, so each of its runs goes alone and reports what it reports alone.
      await batcher.submit(runs).catch(() => waiting.unshift(...runs))
    } else {
      for (const run of runs)
        await runOnce(run).then((output) => (output ? run.resolve(output) : waiting.unshift(run)), run.reject)
    }
    inFlight -= 1
    inFlightWork -= cost
    startWaiting()
  }

  /** A run joins a batch once its set is made, so what it returns does not depend on the runs next to it. */
  const isReady = (run: Run) => sets.get(sizesFor(run))?.ready === true

  /** Fills the free places from the runs that wait, each with as many runs as fit in a batch. */
  function startWaiting(): void {
    while (waiting.length > 0 && inFlight < places) {
      const count = Math.max(1, batcher?.fit(waiting, isReady) ?? 1)
      let cost = 0
      if (macs !== undefined) {
        for (let k = 0; k < count; k++) {
          const run = waiting[k]
          if (run === undefined) continue
          const fit = sizesFor(run)
          if (!tried.has(fit) || sets.has(fit)) cost += macs(run.n)
        }
      }
      if (inFlight > 0 && cost > 0 && inFlightWork + cost > MAX_IN_FLIGHT_MACS) break
      void start(waiting.splice(0, count), cost)
    }
  }

  // The first run of a tick starts at once. The runs after it in that tick wait for its end, to share a submit.
  let gathering = false
  function enqueue(run: Run): void {
    waiting.push(run)
    if (gathering) return
    startWaiting()
    if (batcher === undefined) return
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
