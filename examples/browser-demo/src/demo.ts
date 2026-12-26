// The demo's logic (SPEC.md section 12): loads the promoted tag and retrieve examples on the CPU and on WebGPU, runs
// each fixed dev input through both, and compares their logits and decoded results within the example's parity
// tolerance. The decoded results and the timings come from each example's built package (`entries`, the
// `dist/index.mjs` that `gpu-engine build` writes), the path an app runs. Its `run` returns a tag model's labels, not
// its logits, so the logits come from a second load with `runLogits`, the internal function `gpu-engine parity`
// compares with, from the library source and the weights the package bundles. The page renders the result; a test runs
// it in Node.
import { loadModel } from '../../../src/runtime/load.ts'
import { runLogits } from '../../../src/runtime/logits.ts'
import type { BackendRequest, GpuEntryPoint, Inspection, Model, RunError, RunResult } from '../../../src/types.ts'
import type retrieveModel from '../../retrieve/command-lookup.model.ts'
import { table } from '../../retrieve/src/table.ts'
import { weightsHex as retrieveWeights } from '../../retrieve/src/weights.ts'
import { weightsHex as tagWeights } from '../../tag/src/weights.ts'
import type tagModel from '../../tag/unit-phrases.model.ts'
import { retrieveInputs, tagInputs } from './inputs.ts'
import type { DemoInputs } from './inputs.ts'

export type DemoBackend = 'cpu' | 'webgpu'

/** A built model package: what `gpu-engine build` writes to `dist/index.mjs`. */
export interface ShippedEntry {
  load(options: { readonly backend: BackendRequest; readonly gpu?: GpuEntryPoint }): Promise<ShippedModel>
}

export interface ShippedModel {
  run(text: string): Promise<RunResult<unknown>>
  inspect(): Inspection
  destroy(): Promise<void>
}

export interface DemoOptions {
  /** The built packages of examples/tag and examples/retrieve. */
  readonly entries: { readonly tag: ShippedEntry; readonly retrieve: ShippedEntry }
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

/** The adapter each WebGPU device of a model opened on: each load requests its own. */
export interface ModelAdapters {
  /** The built package's device: its decoded results and timings. */
  readonly shipped: AdapterReport | null
  /** The second load's device: its logits and head output. */
  readonly logits: AdapterReport | null
}

export interface Timing {
  readonly loadMs: number
  /** The first run, cold: on WebGPU it includes the first dispatch and readback. */
  readonly firstRunMs: number
  /** Median and total of the timed runs (`rounds` passes over every input) that returned no error. */
  readonly medianRunMs: number
  readonly totalRunMs: number
  readonly runs: number
  /** Timed runs that returned an error: not timed, and their errors are in the model's `errors`. */
  readonly failed: number
}

export interface RowReport {
  readonly input: string
  /** The decoded result on each backend: what the example's built package returns. */
  readonly cpu: unknown
  readonly webgpu: unknown
  /** The head output of the runtime model, compared too: the labels per token (tag) or the three best row ids (retrieve). */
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
  /** Null when WebGPU did not run. Absent in a result recorded before the page named them. */
  readonly adapters?: ModelAdapters | null
  readonly tolerance: number
  readonly inputs: number
  readonly maxDifference: number | null
  readonly worstInput: string | null
  readonly decodeDiffers: number
  readonly headDiffers: number
  /** `inspect().reason` of each loaded package: the backend that ran and why. */
  readonly reasons: { readonly cpu: string; readonly webgpu: string | null }
  readonly timings: { readonly cpu: Timing | null; readonly webgpu: Timing | null }
  readonly errors: readonly string[]
  /** Every decoded result agrees, no run returns an error, every logit is finite, and the largest difference is within the tolerance. */
  readonly pass: boolean
  readonly rows: readonly RowReport[]
}

export interface DemoResult {
  readonly kind: 'gpu-engine browser demo'
  readonly date: string
  readonly userAgent: string
  /** `available`, or why WebGPU is not. */
  readonly webgpu: string
  /**
   * The adapter every WebGPU device ran on; null without WebGPU or when the devices ran on different adapters. A
   * result recorded before `adapters` names the adapter the page found first, which opened no device.
   */
  readonly adapter: AdapterReport | null
  /** Each distinct adapter a device ran on, in the order they opened. Absent in a result recorded before it. */
  readonly adapters?: readonly AdapterReport[]
  readonly clock: string
  readonly rounds: number
  readonly pass: boolean
  readonly models: readonly ModelReport[]
}

/** One example on one backend: its built package, and the runtime model for its logits and head output. */
interface Loaded {
  readonly shipped: ShippedModel
  readonly model: Model
  /** The head output of `model`: the labels per token (tag) or the three best row ids (retrieve). */
  head(input: string): Promise<RunResult<unknown>>
}

interface Subject {
  readonly head: 'tag' | 'retrieve'
  readonly compared: string
  readonly set: DemoInputs
  entry(options: DemoOptions): ShippedEntry
  load(backend: BackendRequest, gpu: GpuEntryPoint | undefined): Promise<Omit<Loaded, 'shipped'>>
}

function bytes(hex: string): Uint8Array {
  // Damaged hex reads as parseInt reads it, so loadModel reports the bytes it finds broken.
  if (/[^0-9a-f]/i.test(hex)) {
    return Uint8Array.from({ length: hex.length / 2 }, (_, index) =>
      Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16),
    )
  }
  const len = hex.length >>> 1
  const out = new Uint8Array(len)
  for (let i = 0; i < len; i++) {
    const hi = hex.charCodeAt(i << 1)
    const lo = hex.charCodeAt((i << 1) | 1)
    out[i] = ((hi <= 57 ? hi - 48 : (hi | 32) - 87) << 4) | (lo <= 57 ? lo - 48 : (lo | 32) - 87)
  }
  return out
}

const subjects: readonly Subject[] = [
  {
    head: 'tag',
    compared: 'logits per token and label, the labels, and the decoded result',
    set: tagInputs,
    entry: (options) => options.entries.tag,
    async load(backend, gpu) {
      const model = await loadModel<typeof tagModel>(bytes(tagWeights), { backend, gpu })
      return { model, head: (input) => model.run(input) }
    },
  },
  {
    head: 'retrieve',
    compared: 'the score of every table row, the three best rows, and the decoded result',
    set: retrieveInputs,
    entry: (options) => options.entries.retrieve,
    async load(backend, gpu) {
      const model = await loadModel<typeof retrieveModel>(bytes(retrieveWeights), { backend, gpu, table })
      return {
        model,
        async head(input) {
          const [error, ranking] = await model.run(input, { limit: 3 })
          return error === undefined ? [undefined, ranking.map((match) => match.id)] : [error, undefined]
        },
      }
    },
  },
]

/**
 * An entry point that asks `gpu` for a fresh adapter at most once, and records it only after it opens a device.
 */
function freshAdapter(gpu: GpuEntryPoint): {
  readonly opened: () => AdapterReport | null
  readonly entry: GpuEntryPoint
} {
  let handed = false
  let opened: AdapterReport | null = null
  const requestAdapter = async () => {
    if (handed) return null
    handed = true
    const adapter = await gpu.requestAdapter()
    if (adapter === null) return null
    const requestDevice: unknown = Reflect.get(adapter, 'requestDevice')
    if (typeof requestDevice !== 'function') return adapter
    const report = describeAdapter(adapter)
    return {
      info: report,
      async requestDevice(...args: unknown[]) {
        const device: unknown = await Reflect.apply(requestDevice, adapter, args)
        opened = report
        return device
      },
    }
  }
  return { opened: () => opened, entry: { requestAdapter } }
}

/**
 * Loads the built package and the runtime model, on WebGPU each on a fresh adapter; `loadMs` times the package's
 * `load` alone, with its adapter request, as an app's `load` makes one.
 */
async function loadBoth(
  subject: Subject,
  options: DemoOptions,
  backend: DemoBackend,
): Promise<{ readonly loaded: Loaded; readonly loadMs: number; readonly adapters: ModelAdapters | null }> {
  const gpu = backend === 'webgpu' ? options.gpu : undefined
  const start = options.now()
  const shippedGpu = gpu === undefined ? undefined : freshAdapter(gpu)
  const shipped = await subject.entry(options).load({ backend, gpu: shippedGpu?.entry })
  const loadMs = options.now() - start
  const logitsGpu = gpu === undefined ? undefined : freshAdapter(gpu)
  const loaded = { shipped, ...(await subject.load(backend, logitsGpu?.entry)) }
  const adapters =
    shippedGpu === undefined || logitsGpu === undefined
      ? null
      : { shipped: shippedGpu.opened(), logits: logitsGpu.opened() }
  return { loaded, loadMs, adapters }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function textOf(source: unknown, name: string): string {
  const value: unknown = typeof source === 'object' && source !== null ? Reflect.get(source, name) : undefined
  return typeof value === 'string' ? value : ''
}

/** Whether the entry point finds an adapter, and which. It opens no device: each load requests its own adapter. */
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
  return { webgpu: 'available', adapter: describeAdapter(adapter) }
}

/** An adapter named as `gpu-engine parity` names it: `adapter.info` vendor, architecture and description. */
function describeAdapter(adapter: object): AdapterReport {
  const info: unknown = Reflect.get(adapter, 'info')
  const vendor = textOf(info, 'vendor')
  const architecture = textOf(info, 'architecture')
  const description = textOf(info, 'description')
  const fallback: unknown =
    typeof info === 'object' && info !== null && 'isFallbackAdapter' in info
      ? Reflect.get(info, 'isFallbackAdapter')
      : Reflect.get(adapter, 'isFallbackAdapter')
  return {
    name: [vendor, architecture, description].filter(Boolean).join(' ') || 'unnamed adapter',
    vendor,
    architecture,
    device: textOf(info, 'device'),
    description,
    fallback: typeof fallback === 'boolean' ? fallback : null,
  }
}

/** The page's adapter line: the adapter every device ran on, each adapter when they differ, or `none`. */
export function adapterText(result: Pick<DemoResult, 'adapter' | 'adapters'>): string {
  if (result.adapter !== null) return result.adapter.name
  const adapters = result.adapters ?? []
  return adapters.length === 0 ? 'none' : `differs per device: ${adapters.map((adapter) => adapter.name).join('; ')}`
}

/** The page's line on the adapter of each of a model's devices, or undefined when it ran no WebGPU. */
export function modelAdapterText(model: Pick<ModelReport, 'adapters'>): string | undefined {
  if (model.adapters === undefined || model.adapters === null) return undefined
  const { shipped, logits } = model.adapters
  return (
    `WebGPU adapters: the built package (decoded results and timings) on ${shipped?.name ?? 'no device'}; ` +
    `the logits and head output on ${logits?.name ?? 'no device'}.`
  )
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

interface TimedRuns {
  /** The runs that returned no error. */
  readonly times: readonly number[]
  readonly failed: number
}

/** Times `rounds` passes over `inputs`; a run that returns an error is counted in `failed` and reported to `fail`. */
async function timeRuns(
  loaded: Loaded,
  inputs: readonly string[],
  options: DemoOptions,
  fail: (error: RunError) => void,
): Promise<TimedRuns> {
  const times: number[] = []
  let failed = 0
  for (let round = 0; round < options.rounds; round++) {
    for (const input of inputs) {
      const start = options.now()
      const [error] = await loaded.shipped.run(input)
      const elapsed = options.now() - start
      if (error === undefined) {
        times.push(elapsed)
      } else {
        failed++
        fail(error)
      }
    }
  }
  return { times, failed }
}

function timing(loadMs: number, firstRunMs: number, { times, failed }: TimedRuns): Timing {
  return {
    loadMs: ms(loadMs),
    firstRunMs: ms(firstRunMs),
    medianRunMs: ms(median(times)),
    totalRunMs: ms(times.reduce((sum, time) => sum + time, 0)),
    runs: times.length,
    failed,
  }
}

async function runSubject(subject: Subject, options: DemoOptions, webgpu: boolean): Promise<ModelReport> {
  const { inputs, tolerance, example } = subject.set
  const errors = new Set<string>()
  const fail = (backend: DemoBackend, error: RunError) => errors.add(`${backend}: ${error.code}: ${error.message}`)
  const failTimed = (backend: DemoBackend) => (error: RunError) =>
    errors.add(`${backend}: timed run: ${error.code}: ${error.message}`)

  const { loaded: cpu, loadMs: cpuLoadMs } = await loadBoth(subject, options, 'cpu')
  let gpu: Loaded | undefined
  let gpuLoadMs = 0
  let adapters: ModelAdapters | null = null
  if (webgpu) {
    const both = await loadBoth(subject, options, 'webgpu')
    gpu = both.loaded
    gpuLoadMs = both.loadMs
    adapters = both.adapters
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
  let start = 0
  for (const [index, input] of inputs.entries()) {
    start = options.now()
    const [cpuError, cpuOut] = await cpu.shipped.run(input)
    if (index === 0) cpuFirst = options.now() - start
    if (cpuError) fail('cpu', cpuError)
    const [cpuHeadError, cpuHead] = await cpu.head(input)
    if (cpuHeadError) fail('cpu', cpuHeadError)
    let gpuOut: unknown
    let gpuHead: unknown
    if (gpu !== undefined) {
      start = options.now()
      const [gpuError, out] = await gpu.shipped.run(input)
      if (index === 0) gpuFirst = options.now() - start
      if (gpuError) fail('webgpu', gpuError)
      gpuOut = out
      const [gpuHeadError, head] = await gpu.head(input)
      if (gpuHeadError) fail('webgpu', gpuHeadError)
      gpuHead = head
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

    const sameDecoded = gpuOut !== undefined && cpuOut !== undefined && same(cpuOut, gpuOut)
    const sameHead = gpuHead !== undefined && cpuHead !== undefined && same(cpuHead, gpuHead)
    if (gpu !== undefined && !sameDecoded) decodeDiffers++
    if (gpu !== undefined && !sameHead) headDiffers++
    rows.push({
      input,
      cpu: cpuOut ?? null,
      webgpu: gpuOut ?? null,
      cpuHead: cpuHead ?? null,
      webgpuHead: gpuHead ?? null,
      sameDecoded,
      sameHead,
      maxDifference: rowDifference,
    })
  }

  const cpuTimes = await timeRuns(cpu, inputs, options, failTimed('cpu'))
  const gpuTimes = gpu === undefined ? undefined : await timeRuns(gpu, inputs, options, failTimed('webgpu'))
  const reasons = { cpu: cpu.shipped.inspect().reason, webgpu: gpu?.shipped.inspect().reason ?? null }
  for (const loaded of [cpu, gpu]) {
    await loaded?.shipped.destroy()
    await loaded?.model.destroy()
  }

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
    adapters,
    tolerance,
    inputs: inputs.length,
    maxDifference,
    worstInput,
    decodeDiffers,
    headDiffers,
    reasons,
    timings: {
      cpu: timing(cpuLoadMs, cpuFirst, cpuTimes),
      webgpu: gpuTimes === undefined ? null : timing(gpuLoadMs, gpuFirst, gpuTimes),
    },
    errors: [...errors],
    pass,
    rows,
  }
}

/** Runs both models on both backends and compares them. A run error is an entry in the model's `errors`. */
export async function runDemo(options: DemoOptions): Promise<DemoResult> {
  const { webgpu, adapter: found } = await readAdapter(options.gpu)
  const models: ModelReport[] = []
  for (const subject of subjects) models.push(await runSubject(subject, options, found !== null))
  const adapters: AdapterReport[] = []
  for (const model of models) {
    for (const opened of [model.adapters?.shipped, model.adapters?.logits]) {
      if (opened && !adapters.some((adapter) => same(adapter, opened))) adapters.push(opened)
    }
  }
  return {
    kind: 'gpu-engine browser demo',
    date: new Date().toISOString(),
    userAgent: options.userAgent,
    webgpu,
    adapter: adapters.length === 1 ? (adapters[0] ?? null) : null,
    adapters,
    clock: options.clock,
    rounds: options.rounds,
    pass: models.every((model) => model.pass),
    models,
  }
}
