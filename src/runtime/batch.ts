// Batches of overlapping runs (SPEC.md section 9, WebGPU pipeline): many runs in one submit and one readback. Runs of
// one length form a group, and each pass covers a group in one dispatch through the pass's batch form. Everything
// here is made when runs first overlap, so a model whose runs go one at a time pays nothing for it.
//
// Browser-safe like program.ts, which owns the queue and decides what a batch holds.

import type { WgslBatch, WgslPass } from '../kit/ops.ts'
import { scopedGpuWork } from './gpu-work.ts'

const MAP_READ = 0x0001
const COPY_SRC = 0x0004
const COPY_DST = 0x0008
const UNIFORM = 0x0040
const STORAGE = 0x0080
const MAP_MODE_READ = 0x0001
const SHADER_STAGE_COMPUTE = 0x4

/** WebGPU's default offset alignment of uniform and storage bindings, in bytes. No device needs a larger one. */
const ALIGNMENT = 256
/** Distinct run lengths in one batch. */
const MAX_GROUPS = 64
/** Tokens of all runs in one batch. */
const MAX_TOKENS = 2048
/** Floats one activation of a batch holds: 1 MiB, far below the 128 MiB every device can bind. */
const MAX_FLOATS = 1 << 18
/**
 * Floats all runs of one batch return. A run that returns more than half of this, such as the scores of a large
 * table, goes alone: the CPU then decodes one run while the GPU works on the next, which a batch would delay.
 */
const MAX_OUTPUTS = 1 << 14
/** Floats of the widest activation above which a run goes alone: its GPU work outweighs the submit it would save. */
const MAX_RUN_FLOATS = 1 << 14
/** Bytes that aligning the groups can add. */
const SLACK = MAX_GROUPS * ALIGNMENT

/** Batches submitted and not yet read back. Each holds one readback buffer of about `MAX_OUTPUTS` floats. */
export const MAX_BATCHES_IN_FLIGHT = 4

/** One run waiting for the GPU. */
export interface Run {
  readonly input: Int32Array | Float32Array
  readonly n: number
  readonly outputLength: number
  readonly resolve: (output: Float32Array) => void
  readonly reject: (error: unknown) => void
}

export interface BatchOptions {
  /** Input elements per token. */
  readonly inputWidth: number
  /** The widest activation: a batch scratch buffer holds this many floats per token. */
  readonly maxWidth: number
}

export interface Batcher {
  /** `idle` until `compile`, `off` once compiling or a batch failed. Only a `ready` batcher runs batches. */
  readonly state: 'idle' | 'compiling' | 'ready' | 'off'
  /** Compiles the batch passes without blocking. Resolves when they are ready or failed; never rejects. */
  compile(): Promise<void>
  /** How many runs from the start of `waiting` go in one batch. Below 2 the first run goes alone. */
  fit(waiting: readonly Run[]): number
  /** Submits the runs, which `fit` accepted, and resolves to their outputs in order. A failure turns batches off. */
  submit(runs: readonly Run[]): Promise<Float32Array[]>
  /** Frees the buffers. No batch may be in flight. */
  free(): void
}

interface Group {
  readonly n: number
  readonly outputLength: number
  readonly runs: { readonly run: Run; readonly index: number }[]
}

interface Buffers {
  readonly params: GPUBuffer
  readonly input: GPUBuffer
  readonly output: GPUBuffer
  readonly bindGroups: readonly GPUBindGroup[]
}

const align = (bytes: number) => Math.ceil(bytes / ALIGNMENT) * ALIGNMENT

/** Groups the runs by length, in the order the lengths first appear. */
function groupsOf(runs: readonly Run[]): readonly Group[] {
  const groups = new Map<number, Group>()
  for (const [index, run] of runs.entries()) {
    let group = groups.get(run.n)
    if (group === undefined) {
      group = { n: run.n, outputLength: run.outputLength, runs: [] }
      groups.set(run.n, group)
    }
    group.runs.push({ run, index })
  }
  return [...groups.values()]
}

/** Undefined when a pass has no batch form: such a program runs one run per submit. */
export function createBatcher(
  device: GPUDevice,
  weights: GPUBuffer,
  ops: readonly (readonly WgslPass[])[],
  options: BatchOptions,
): Batcher | undefined {
  const steps: { readonly op: number; readonly label: string; readonly batch: WgslBatch }[] = []
  for (const [op, passes] of ops.entries()) {
    for (const { label, batch } of passes) {
      if (batch === undefined) return undefined
      steps.push({ op, label, batch })
    }
  }
  const { inputWidth, maxWidth } = options
  const maxTokens = Math.min(MAX_TOKENS, Math.floor(MAX_FLOATS / maxWidth))
  const inputBytes = align(maxTokens * inputWidth * 4)
  const scratchBytes = align(maxTokens * maxWidth * 4)
  const outputBytes = MAX_OUTPUTS * 4

  // Offsets into the params, input and output buffers arrive with each `setBindGroup`; the scratch buffers are shared
  // by the groups, whose dispatches run as if in order.
  const layoutFor = (first: boolean, last: boolean) => {
    const types = ['read-only-storage', 'uniform', 'read-only-storage', 'storage', 'storage'] as const
    const dynamic = [false, true, first, last, false]
    return device.createBindGroupLayout({
      label: 'gpu-engine batch bindings',
      entries: types.map((type, binding) => ({
        binding,
        visibility: SHADER_STAGE_COMPUTE,
        buffer: { type, hasDynamicOffset: dynamic[binding] ?? false },
      })),
    })
  }
  let state: Batcher['state'] = 'idle'
  let layouts: readonly GPUBindGroupLayout[] = []
  let pipelines: readonly GPUComputePipeline[] = []
  let buffers: Buffers | undefined
  const owned: GPUBuffer[] = []
  const readbacks: GPUBuffer[] = []

  const buffer = (label: string, size: number, usage: number) => {
    const created = device.createBuffer({ label: `batch ${label}`, size, usage })
    owned.push(created)
    return created
  }
  function compilePasses(): Promise<GPUComputePipeline[]> {
    layouts = ops.map((_, k) => layoutFor(k === 0, k === ops.length - 1))
    const pipelineLayouts = layouts.map((layout) => device.createPipelineLayout({ bindGroupLayouts: [layout] }))
    return Promise.all(
      steps.map(({ op, label, batch }) => {
        const module = device.createShaderModule({ label: `${label} batch`, code: batch.code })
        return device.createComputePipelineAsync({
          label: `${label} batch`,
          layout: pipelineLayouts[op] ?? 'auto',
          compute: { module, entryPoint: 'main' },
        })
      }),
    )
  }

  function allocate(): Buffers {
    const params = buffer('params', SLACK, UNIFORM | COPY_DST)
    // A dynamic offset moves a binding of fixed size, so these two hold one full binding after the last offset.
    const input = buffer('input', 2 * inputBytes + SLACK, STORAGE | COPY_DST)
    const output = buffer('output', 2 * outputBytes + SLACK, STORAGE | COPY_SRC)
    const scratch = [buffer('scratch a', scratchBytes, STORAGE), buffer('scratch b', scratchBytes, STORAGE)] as const
    const temp = buffer('temp', 2 * scratchBytes, STORAGE)
    const bindGroups = layouts.map((layout, k) => {
      const from = k === 0 ? { buffer: input, size: inputBytes } : { buffer: scratch[(k - 1) % 2 === 0 ? 0 : 1] }
      const to = k === ops.length - 1 ? { buffer: output, size: outputBytes } : { buffer: scratch[k % 2 === 0 ? 0 : 1] }
      const resources = [{ buffer: weights }, { buffer: params, size: 16 }, from, to, { buffer: temp }]
      return device.createBindGroup({
        label: `batch op ${k}`,
        layout,
        entries: resources.map((resource, binding) => ({ binding, resource })),
      })
    })
    return { params, input, output, bindGroups }
  }

  async function submit(runs: readonly Run[]): Promise<Float32Array[]> {
    const groups = groupsOf(runs)
    let readback: GPUBuffer | undefined
    let used = 0
    try {
      const { work, error } = scopedGpuWork(device, () => {
        buffers ??= allocate()
        const { params, input, output, bindGroups } = buffers
        const paramsData = new Uint32Array((groups.length * ALIGNMENT) / 4)
        const inputData = new Int32Array((inputBytes + SLACK) / 4)
        const inputFloats = new Float32Array(inputData.buffer)
        const target =
          readbacks.pop() ??
          device.createBuffer({ label: 'batch readback', size: outputBytes + SLACK, usage: MAP_READ | COPY_DST })
        readback = target
        const encoder = device.createCommandEncoder()
        const compute = encoder.beginComputePass()
        let inputOffset = 0
        for (const [g, { n, outputLength, runs: members }] of groups.entries()) {
          const count = members.length
          paramsData.set([n * count, count, n], (g * ALIGNMENT) / 4)
          for (const [b, { run }] of members.entries()) {
            const at = inputOffset / 4 + b * n * inputWidth
            const values = run.input.subarray(0, n * inputWidth)
            if (values instanceof Float32Array) inputFloats.set(values, at)
            else inputData.set(values, at)
          }
          for (const [s, { op, batch }] of steps.entries()) {
            const pipeline = pipelines[s]
            if (pipeline === undefined) throw new Error('the batch pipelines are not compiled')
            const offsets = [g * ALIGNMENT]
            if (op === 0) offsets.push(inputOffset)
            if (op === ops.length - 1) offsets.push(used)
            const [x, y, z] = batch.dispatch(n, count)
            compute.setPipeline(pipeline)
            compute.setBindGroup(0, bindGroups[op] ?? null, offsets)
            compute.dispatchWorkgroups(x, y, z)
          }
          inputOffset += align(count * n * inputWidth * 4)
          used += align(count * outputLength * 4)
        }
        compute.end()
        device.queue.writeBuffer(params, 0, paramsData)
        device.queue.writeBuffer(input, 0, inputData, 0, inputOffset / 4)
        encoder.copyBufferToBuffer(output, 0, target, 0, used)
        device.queue.submit([encoder.finish()])
        return target.mapAsync(MAP_MODE_READ, 0, used).then(() => target)
      })
      const scopeError = await error
      if (scopeError) throw new Error(`batch failed ${scopeError}`)
      const mapped = await work
      if (mapped.status === 'rejected') throw mapped.reason
      const values = new Float32Array(mapped.value.getMappedRange(0, used))
      const outputs: Float32Array[] = []
      let offset = 0
      for (const { outputLength, runs: members } of groups) {
        for (const [b, { index }] of members.entries()) {
          const start = offset / 4 + b * outputLength
          outputs[index] = values.slice(start, start + outputLength)
        }
        offset += align(members.length * outputLength * 4)
      }
      mapped.value.unmap()
      readbacks.push(mapped.value)
      return outputs
    } catch (cause) {
      readback?.destroy()
      state = 'off'
      throw cause
    }
  }

  return {
    get state() {
      return state
    },
    async compile() {
      state = 'compiling'
      try {
        const { work, error } = scopedGpuWork(device, compilePasses)
        const [compiled, scopeError] = await Promise.all([work, error])
        if (compiled.status === 'rejected' || scopeError !== undefined) {
          state = 'off'
          return
        }
        pipelines = compiled.value
        state = 'ready'
      } catch {
        state = 'off'
      }
    },
    fit(waiting) {
      const lengths = new Set<number>()
      let tokens = 0
      let outputs = 0
      let count = 0
      for (const { n, outputLength } of waiting) {
        if (n === 0 || n * maxWidth > MAX_RUN_FLOATS) break
        tokens += n
        outputs += outputLength
        lengths.add(n)
        if (tokens > maxTokens || outputs > MAX_OUTPUTS || lengths.size > MAX_GROUPS) break
        count += 1
      }
      return count
    },
    submit,
    free() {
      for (const item of [...owned, ...readbacks]) item.destroy()
      owned.length = 0
      readbacks.length = 0
      buffers = undefined
    },
  }
}
