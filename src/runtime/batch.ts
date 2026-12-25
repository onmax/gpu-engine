// Batches of overlapping runs (SPEC.md section 9, WebGPU pipeline): many runs in one submit and one readback. Runs of
// one length form a group, and each pass covers a group in one dispatch, through the pipeline a run alone uses. The
// buffers are made by the first batch, so a model whose runs go one at a time pays nothing for them.
//
// Browser-safe like program.ts, which owns the queue and decides what a batch holds.

import type { WgslPass } from '../kit/ops.ts'
import { scopedGpuWork } from './gpu-work.ts'

const MAP_READ = 0x0001
const COPY_SRC = 0x0004
const COPY_DST = 0x0008
const UNIFORM = 0x0040
const STORAGE = 0x0080
const MAP_MODE_READ = 0x0001

/** WebGPU's default offset alignment of uniform and storage bindings, in bytes. No device needs a larger one. */
const ALIGNMENT = 256
/** Distinct run lengths in one batch. */
const MAX_GROUPS = 64
/** Floats one activation of a batch holds. Four times as many made no measured burst more than 7% faster. */
const MAX_FLOATS = 1 << 16
/**
 * Floats all runs of one batch return. A run that returns more than half of this, such as the scores of a large
 * table, goes alone: the CPU then decodes one run while the GPU works on the next, which a batch would delay.
 */
const MAX_OUTPUTS = 1 << 14
/** Bytes that aligning the groups can add. */
const SLACK = MAX_GROUPS * ALIGNMENT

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

/** One pass of the program: op `op` runs it, and its pipeline has the program's bind group layout. */
export interface BatchStep {
  readonly op: number
  readonly pass: WgslPass
  readonly pipeline: GPUComputePipeline
}

export interface Batcher {
  /** True once a batch failed. Every run goes alone from then on. */
  readonly off: boolean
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

export function createBatcher(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  weights: GPUBuffer,
  steps: readonly BatchStep[],
  options: BatchOptions,
): Batcher {
  const { inputWidth, maxWidth } = options
  const lastOp = steps.at(-1)?.op ?? 0
  const maxTokens = Math.floor(MAX_FLOATS / maxWidth)
  const inputBytes = align(maxTokens * inputWidth * 4)
  const scratchBytes = align(maxTokens * maxWidth * 4)
  const outputBytes = MAX_OUTPUTS * 4
  let off = false
  let buffers: Buffers | undefined
  const owned: GPUBuffer[] = []
  const readbacks: GPUBuffer[] = []

  const buffer = (label: string, size: number, usage: number) => {
    const created = device.createBuffer({ label: `batch ${label}`, size, usage })
    owned.push(created)
    return created
  }

  function allocate(): Buffers {
    const params = buffer('params', SLACK, UNIFORM | COPY_DST)
    // A dynamic offset moves a binding of fixed size, so these two hold one full binding after the last offset.
    const input = buffer('input', 2 * inputBytes + SLACK, STORAGE | COPY_DST)
    const output = buffer('output', 2 * outputBytes + SLACK, STORAGE | COPY_SRC)
    // The groups share the scratch buffers: their dispatches run as if in order.
    const scratch = [buffer('scratch a', scratchBytes, STORAGE), buffer('scratch b', scratchBytes, STORAGE)] as const
    const temp = buffer('temp', 2 * scratchBytes, STORAGE)
    const bindGroups = Array.from({ length: lastOp + 1 }, (_, k) => {
      const from = k === 0 ? { buffer: input, size: inputBytes } : { buffer: scratch[k % 2 === 1 ? 0 : 1] }
      const to = k === lastOp ? { buffer: output, size: outputBytes } : { buffer: scratch[k % 2 === 0 ? 0 : 1] }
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
          paramsData.set([n * count, n], (g * ALIGNMENT) / 4)
          for (const [b, { run }] of members.entries()) {
            const at = inputOffset / 4 + b * n * inputWidth
            const values = run.input.subarray(0, n * inputWidth)
            if (values instanceof Float32Array) inputFloats.set(values, at)
            else inputData.set(values, at)
          }
          for (const { op, pass, pipeline } of steps) {
            const [x, y, z] = pass.dispatch(n * count, count)
            compute.setPipeline(pipeline)
            compute.setBindGroup(0, bindGroups[op] ?? null, [
              g * ALIGNMENT,
              op === 0 ? inputOffset : 0,
              op === lastOp ? used : 0,
            ])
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
      off = true
      throw cause
    }
  }

  return {
    get off() {
      return off
    },
    fit(waiting) {
      if (off) return 1
      const lengths = new Set<number>()
      let tokens = 0
      let outputs = 0
      let count = 0
      for (const { n, outputLength } of waiting) {
        if (n === 0) break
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
