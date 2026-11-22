// The demo's logic (SPEC.md section 12): loads the promoted tag and retrieve examples on the CPU and on WebGPU, runs
// each fixed dev input through both, and compares their logits and decoded results within the example's parity
// tolerance. The public runtime returns a tag model's labels, not its logits, so this imports `runLogits`, the
// internal function `gpu-engine parity` compares with, from the library source. The page renders the result; a test
// runs it in Node.
import { loadModel, runLogits } from '../../../src/runtime/load.ts'
import type { BackendRequest, GpuEntryPoint, Model, RunResult } from '../../../src/types.ts'
import type retrieveModel from '../../retrieve/command-lookup.model.ts'
import { decode as decodeRetrieve } from '../../retrieve/src/decode.ts'
import { table } from '../../retrieve/src/table.ts'
import { weightsHex as retrieveWeights } from '../../retrieve/src/weights.ts'
import { decode as decodeTag } from '../../tag/src/decode.ts'
import { weightsHex as tagWeights } from '../../tag/src/weights.ts'
import type tagModel from '../../tag/unit-phrases.model.ts'
import { retrieveInputs, tagInputs } from './inputs.ts'
import type { DemoInputs } from './inputs.ts'

export type DemoBackend = 'cpu' | 'webgpu'

export interface DemoOptions {
  /** `navigator.gpu` in a browser, `create([])` from the `webgpu` package in Node, or undefined. */
  readonly gpu: GpuEntryPoint | undefined
  readonly userAgent: string
  /** A clock in milliseconds, such as `performance.now`. */
  readonly now: () => number
  /** What the clock is, for the record: browsers coarsen `performance.now` unless the page is cross-origin isolated. */
  readonly clock: string
  /** Timed passes over every input per backend, after the compared pass. */
  readonly rounds: number
}

export interface AdapterReport {
  /** Vendor, architecture and description, as `gpu-engine parity` names an adapter. */
  readonly name: string
  readonly vendor: string
  readonly architecture: string
  readonly device: string
  readonly description: string
  /** `isFallbackAdapter` when the browser reports it: true for a software adapter. */
  readonly fallback: boolean | null
}

export interface Timing {
  readonly loadMs: number
  /** The first run, cold: on WebGPU it includes the first dispatch and readback. */
  readonly firstRunMs: number
  /** Median and total of the timed runs (`rounds` passes over every input). */
  readonly medianRunMs: number
  readonly totalRunMs: number
  readonly runs: number
}

export interface RowReport {
  readonly input: string
  /** The decoded result on each backend: what the example's shipped entry returns. */
  readonly cpu: unknown
  readonly webgpu: unknown
  /** The head output, compared too: the labels per token (tag) or the three best row ids (retrieve). */
  readonly cpuHead: unknown
  readonly webgpuHead: unknown
  readonly sameDecoded: boolean
  readonly sameHead: boolean
  /** The largest absolute logit difference on this input (retrieve: score difference), or null when not compared. */
  readonly maxDifference: number | null
}

export interface ModelReport {
  readonly example: string
  readonly head: 'tag' | 'retrieve'
  readonly compared: string
  readonly tolerance: number
  readonly inputs: number
  readonly maxDifference: number | null
  readonly worstInput: string | null
  readonly decodeDiffers: number
  readonly headDiffers: number
  /** `inspect().reason` of each loaded model: the backend that ran and why. */
  readonly reasons: { readonly cpu: string; readonly webgpu: string | null }
  readonly timings: { readonly cpu: Timing | null; readonly webgpu: Timing | null }
  readonly errors: readonly string[]
  /** Every decoded result agrees, every logit is finite, and the largest difference is within the tolerance. */
  readonly pass: boolean
  readonly rows: readonly RowReport[]
}

export interface DemoResult {
  readonly kind: 'gpu-engine browser demo'
  readonly date: string
  readonly userAgent: string
  /** `available`, or why WebGPU is not. */
  readonly webgpu: string
  readonly adapter: AdapterReport | null
  readonly clock: string
  readonly rounds: number
  readonly pass: boolean
  readonly models: readonly ModelReport[]
}

interface Output {
  readonly head: unknown
  readonly decoded: unknown
}

/** One loaded model: the runtime model for logits, `inspect` and `destroy`, and a run that decodes. */
interface Loaded {
  readonly model: Model
  run(input: string): Promise<RunResult<Output>>
}

interface Subject {
  readonly head: 'tag' | 'retrieve'
  readonly compared: string
  readonly set: DemoInputs
  load(backend: BackendRequest, gpu: GpuEntryPoint | undefined): Promise<Loaded>
}

function bytes(hex: string): Uint8Array {
  return Uint8Array.from({ length: hex.length / 2 }, (_, index) =>
    Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16),
  )
}

const subjects: readonly Subject[] = [
  {
    head: 'tag',
    compared: 'logits per token and label, the labels, and the decoded result',
    set: tagInputs,
    async load(backend, gpu) {
      const model = await loadModel<typeof tagModel>(bytes(tagWeights), { backend, gpu })
      return {
        model,
        async run(input) {
          const [error, tags] = await model.run(input)
          return error === undefined ? [undefined, { head: tags, decoded: decodeTag(tags, input) }] : [error, undefined]
        },
      }
    },
  },
  {
    head: 'retrieve',
    compared: 'the score of every table row, the three best rows, and the decoded result',
    set: retrieveInputs,
    async load(backend, gpu) {
      const model = await loadModel<typeof retrieveModel>(bytes(retrieveWeights), { backend, gpu, table })
      return {
        model,
        async run(input) {
          const [error, ranking] = await model.run(input)
          if (error !== undefined) return [error, undefined]
          return [undefined, { head: ranking.slice(0, 3).map((match) => match.id), decoded: decodeRetrieve(ranking) }]
        },
      }
    },
  },
]

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function textOf(source: unknown, name: string): string {
  const value: unknown = typeof source === 'object' && source !== null ? Reflect.get(source, name) : undefined
  return typeof value === 'string' ? value : ''
}

/** The adapter the entry point finds, read as `gpu-engine parity` reads it; the models request their own. */
export async function readAdapter(
  gpu: GpuEntryPoint | undefined,
): Promise<{ readonly webgpu: string; readonly adapter: AdapterReport | null }> {
  if (gpu === undefined) return { webgpu: 'no WebGPU entry point (navigator.gpu is missing)', adapter: null }
  let adapter: object | null
  try {
    adapter = await gpu.requestAdapter()
  } catch (error) {
    return { webgpu: `requestAdapter failed: ${messageOf(error)}`, adapter: null }
  }
  if (adapter === null) return { webgpu: 'no WebGPU adapter', adapter: null }
  const info: unknown = Reflect.get(adapter, 'info')
  const vendor = textOf(info, 'vendor')
  const architecture = textOf(info, 'architecture')
  const description = textOf(info, 'description')
  const fallback: unknown =
    typeof info === 'object' && info !== null && 'isFallbackAdapter' in info
      ? Reflect.get(info, 'isFallbackAdapter')
      : Reflect.get(adapter, 'isFallbackAdapter')
  return {
    webgpu: 'available',
    adapter: {
      name: [vendor, architecture, description].filter(Boolean).join(' ') || 'unnamed adapter',
      vendor,
      architecture,
      device: textOf(info, 'device'),
      description,
      fallback: typeof fallback === 'boolean' ? fallback : null,
    },
  }
}

function median(values: readonly number[]): number {
  const sorted = values.toSorted((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  if (sorted.length === 0) return 0
  return sorted.length % 2 === 1 ? (sorted[middle] ?? 0) : ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2
}

/** Milliseconds rounded to a microsecond, so the JSON stays short. */
function ms(value: number): number {
  return Math.round(value * 1000) / 1000
}

function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

function allFinite(values: Float32Array): boolean {
  return values.every((value) => Number.isFinite(value))
}

async function timeRuns(loaded: Loaded, inputs: readonly string[], options: DemoOptions): Promise<number[]> {
  const times: number[] = []
  for (let round = 0; round < options.rounds; round++) {
    for (const input of inputs) {
      const start = options.now()
      await loaded.run(input)
      times.push(options.now() - start)
    }
  }
  return times
}

function timing(loadMs: number, firstRunMs: number, times: readonly number[]): Timing {
  return {
    loadMs: ms(loadMs),
    firstRunMs: ms(firstRunMs),
    medianRunMs: ms(median(times)),
    totalRunMs: ms(times.reduce((sum, time) => sum + time, 0)),
    runs: times.length,
  }
}

async function runSubject(subject: Subject, options: DemoOptions, webgpu: boolean): Promise<ModelReport> {
  const { inputs, tolerance, example } = subject.set
  const errors = new Set<string>()
  const fail = (backend: DemoBackend, error: { readonly code: string; readonly message: string }) =>
    errors.add(`${backend}: ${error.code}: ${error.message}`)

  let start = options.now()
  const cpu = await subject.load('cpu', undefined)
  const cpuLoadMs = options.now() - start
  let gpu: Loaded | undefined
  let gpuLoadMs = 0
  if (webgpu) {
    start = options.now()
    gpu = await subject.load('webgpu', options.gpu)
    gpuLoadMs = options.now() - start
  } else {
    errors.add('webgpu: not run, no WebGPU adapter')
  }

  const rows: RowReport[] = []
  let maxDifference: number | null = null
  let worstInput: string | null = null
  let decodeDiffers = 0
  let headDiffers = 0
  let cpuFirst = 0
  let gpuFirst = 0
  for (const [index, input] of inputs.entries()) {
    start = options.now()
    const [cpuError, cpuOut] = await cpu.run(input)
    if (index === 0) cpuFirst = options.now() - start
    if (cpuError) fail('cpu', cpuError)
    let gpuOut: Output | undefined
    if (gpu !== undefined) {
      start = options.now()
      const [gpuError, out] = await gpu.run(input)
      if (index === 0) gpuFirst = options.now() - start
      if (gpuError) fail('webgpu', gpuError)
      gpuOut = out
    }

    let rowDifference: number | null = null
    if (gpu !== undefined) {
      const [cpuLogitsError, cpuRaw] = await runLogits(cpu.model, input)
      const [gpuLogitsError, gpuRaw] = await runLogits(gpu.model, input)
      if (cpuLogitsError) fail('cpu', cpuLogitsError)
      if (gpuLogitsError) fail('webgpu', gpuLogitsError)
      if (cpuRaw !== undefined && gpuRaw !== undefined) {
        if (!allFinite(cpuRaw.logits) || !allFinite(gpuRaw.logits) || cpuRaw.logits.length !== gpuRaw.logits.length) {
          errors.add(`a logit is not finite, or the backends return different lengths, on "${input}"`)
        } else {
          rowDifference = 0
          for (const [at, value] of cpuRaw.logits.entries()) {
            rowDifference = Math.max(rowDifference, Math.abs(value - (gpuRaw.logits[at] ?? Number.NaN)))
          }
          if (maxDifference === null || rowDifference > maxDifference) {
            maxDifference = rowDifference
            worstInput = input
          }
        }
      }
    }

    const sameDecoded = gpuOut !== undefined && cpuOut !== undefined && same(cpuOut.decoded, gpuOut.decoded)
    const sameHead = gpuOut !== undefined && cpuOut !== undefined && same(cpuOut.head, gpuOut.head)
    if (gpu !== undefined && !sameDecoded) decodeDiffers++
    if (gpu !== undefined && !sameHead) headDiffers++
    rows.push({
      input,
      cpu: cpuOut?.decoded ?? null,
      webgpu: gpuOut?.decoded ?? null,
      cpuHead: cpuOut?.head ?? null,
      webgpuHead: gpuOut?.head ?? null,
      sameDecoded,
      sameHead,
      maxDifference: rowDifference,
    })
  }

  const cpuTimes = await timeRuns(cpu, inputs, options)
  const gpuTimes = gpu === undefined ? [] : await timeRuns(gpu, inputs, options)
  const reasons = { cpu: cpu.model.inspect().reason, webgpu: gpu?.model.inspect().reason ?? null }
  await cpu.model.destroy()
  await gpu?.model.destroy()

  const pass =
    gpu !== undefined &&
    errors.size === 0 &&
    decodeDiffers === 0 &&
    maxDifference !== null &&
    maxDifference <= tolerance
  return {
    example,
    head: subject.head,
    compared: subject.compared,
    tolerance,
    inputs: inputs.length,
    maxDifference,
    worstInput,
    decodeDiffers,
    headDiffers,
    reasons,
    timings: {
      cpu: timing(cpuLoadMs, cpuFirst, cpuTimes),
      webgpu: gpu === undefined ? null : timing(gpuLoadMs, gpuFirst, gpuTimes),
    },
    errors: [...errors],
    pass,
    rows,
  }
}

/** Runs both models on both backends and compares them. A run error is an entry in the model's `errors`. */
export async function runDemo(options: DemoOptions): Promise<DemoResult> {
  const { webgpu, adapter } = await readAdapter(options.gpu)
  const models: ModelReport[] = []
  for (const subject of subjects) models.push(await runSubject(subject, options, adapter !== null))
  return {
    kind: 'gpu-engine browser demo',
    date: new Date().toISOString(),
    userAgent: options.userAgent,
    webgpu,
    adapter,
    clock: options.clock,
    rounds: options.rounds,
    pass: models.every((model) => model.pass),
    models,
  }
}
