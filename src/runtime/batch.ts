// Batches of overlapping runs (SPEC.md section 9, WebGPU pipeline): many runs in one submit and one readback. Runs of
// one length form a group, and each pass covers a group in one dispatch, through the pipeline a run alone uses. The
// buffers are made by the first batch, for what it holds, and replaced when a later one needs more, so a model whose
// runs go one at a time pays nothing for them.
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
  /** How many runs from the start of `waiting`, all `ready`, go in one batch. Below 2 the first run goes alone. */
  fit(waiting: readonly Run[], ready: (run: Run) => boolean): number
  /**
   * Submits the runs, which `fit` accepted, and resolves each. Rejects when the batch fails, and from then on
   * `fit` sends every run alone. The runs alone report the cause, so the error does not.
   */
  submit(runs: readonly Run[]): Promise<void>
  /** Frees the buffers. No batch may be in flight. */
  free(): void
}

/** What a batch needs, and what the buffers hold. */
interface Capacity {
  readonly tokens: number
  /** Floats the runs return. */
  readonly outputs: number
  /** Distinct run lengths. */
  readonly groups: number
}

interface Buffers extends Capacity {
  readonly params: GPUBuffer
  readonly input: GPUBuffer
  readonly output: GPUBuffer
  readonly bindGroups: readonly GPUBindGroup[]
}

const align = (bytes: number) => Math.ceil(bytes / ALIGNMENT) * ALIGNMENT
/** The least power of two that holds `need`, and no less than `have`. */
const grow = (have: number, need: number) => Math.max(have, 2 ** Math.ceil(Math.log2(need)))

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
  let off = false
  let buffers: Buffers | undefined
  // Every buffer of `buffers`, also of one whose allocation threw.
  let made: GPUBuffer[] = []
  // Readback buffers no batch is using.
  const readbacks: GPUBuffer[] = []

  const buffer = (label: string, size: number, usage: number) => {
    const created = device.createBuffer({ label: `batch ${label}`, size, usage })
    made.push(created)
    return created
  }

  /** The buffers, replaced when they hold less than `need`. The queue still finishes the batches on the old ones. */
  function allocate(need: Capacity): Buffers {
    const has = buffers ?? { tokens: 0, outputs: 0, groups: 0 }
    if (buffers && need.tokens <= has.tokens && need.outputs <= has.outputs && need.groups <= has.groups) return buffers
    for (const item of made) item.destroy()
    made = []
    const tokens = Math.min(maxTokens, grow(has.tokens, need.tokens))
    const outputs = grow(has.outputs, need.outputs)
    const groups = grow(has.groups, need.groups)
    const slack = groups * ALIGNMENT
    const inputBytes = align(tokens * inputWidth * 4)
    const scratchBytes = align(tokens * maxWidth * 4)
    const outputBytes = align(outputs * 4)
    const params = buffer('params', slack, UNIFORM | COPY_DST)
    // A dynamic offset moves a binding of fixed size, so these two hold one full binding after the last offset.
    const input = buffer('input', 2 * inputBytes + slack, STORAGE | COPY_DST)
    const output = buffer('output', 2 * outputBytes + slack, STORAGE | COPY_SRC)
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
    buffers = { tokens, outputs, groups, params, input, output, bindGroups }
    return buffers
  }

  /** An idle readback buffer of at least `bytes`, or a new one for a full output buffer. */
  function takeReadback(bytes: number, { outputs, groups }: Capacity): GPUBuffer {
    const idle = readbacks.pop()
    if (idle && idle.size >= bytes) return idle
    idle?.destroy()
    const size = align(outputs * 4) + groups * ALIGNMENT
    return device.createBuffer({ label: 'batch readback', size, usage: MAP_READ | COPY_DST })
  }

  async function submit(runs: readonly Run[]): Promise<void> {
    const groups = new Map<number, Run[]>()
    for (const run of runs) {
      const group = groups.get(run.n)
      if (group) group.push(run)
      else groups.set(run.n, [run])
    }
    // Bytes of the output buffer in use.
    let used = 0
    let readback: GPUBuffer | undefined
    const { work, error } = scopedGpuWork(device, () => {
      const tokens = runs.reduce((sum, { n }) => sum + n, 0)
      const outputs = runs.reduce((sum, { outputLength }) => sum + outputLength, 0)
      const held = allocate({ tokens, outputs, groups: groups.size })
      const { params, input, output, bindGroups } = held
      const slack = groups.size * ALIGNMENT
      const paramsData = new Uint32Array(slack / 4)
      const inputData = new Int32Array(tokens * inputWidth + slack / 4)
      const encoder = device.createCommandEncoder()
      const compute = encoder.beginComputePass()
      let paramsOffset = 0
      let inputOffset = 0
      for (const [n, members] of groups) {
        const count = members.length
        paramsData.set([n * count, n], paramsOffset / 4)
        for (const [b, { input: rows }] of members.entries()) {
          // The bits of the rows, whether they are ids or floats.
          inputData.set(
            new Int32Array(rows.buffer, rows.byteOffset, n * inputWidth),
            inputOffset / 4 + b * n * inputWidth,
          )
        }
        for (const { op, pass, pipeline } of steps) {
          compute.setPipeline(pipeline)
          compute.setBindGroup(0, bindGroups[op] ?? null, [
            paramsOffset,
            op === 0 ? inputOffset : 0,
            op === lastOp ? used : 0,
          ])
          compute.dispatchWorkgroups(...pass.dispatch(n * count, count))
        }
        paramsOffset += ALIGNMENT
        inputOffset += align(count * n * inputWidth * 4)
        for (const { outputLength } of members) used += outputLength * 4
        used = align(used)
      }
      compute.end()
      device.queue.writeBuffer(params, 0, paramsData)
      device.queue.writeBuffer(input, 0, inputData, 0, inputOffset / 4)
      const target = takeReadback(used, held)
      readback = target
      encoder.copyBufferToBuffer(output, 0, target, 0, used)
      device.queue.submit([encoder.finish()])
      return target.mapAsync(MAP_MODE_READ, 0, used).then(() => target)
    })
    try {
      // A failed scope does not wait for the readback, which may never settle.
      if ((await error) !== undefined) throw new Error('batch failed')
      const mapped = await work
      if (mapped.status === 'rejected') throw mapped.reason
      const values = new Float32Array(mapped.value.getMappedRange(0, used))
      let start = 0
      for (const members of groups.values()) {
        for (const { outputLength, resolve } of members) {
          resolve(values.slice(start, start + outputLength))
          start += outputLength
        }
        start = align(start * 4) / 4
      }
      mapped.value.unmap()
      readbacks.push(mapped.value)
    } catch (cause) {
      off = true
      // Destroy cancels a pending map without waiting for it.
      readback?.destroy()
      throw cause
    }
  }

  return {
    fit(waiting, ready) {
      if (off) return 1
      const lengths = new Set<number>()
      let tokens = 0
      let outputs = 0
      let count = 0
      for (const run of waiting) {
        const { n, outputLength } = run
        if (n === 0 || !ready(run)) break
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
      for (const item of [...made, ...readbacks]) item.destroy()
    },
  }
}
