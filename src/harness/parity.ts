// `gpu-engine parity`: trainer equals CPU equals WGSL on dev and edge fixtures. Owner: P0. SPEC.md section 10.
// Reads the promoted weights, the dev sets and, for a retrieve head, the table. Never the test set: dev files go
// through io.ts, which refuses the test folder, and no digest is taken.

import { writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { diagnostic, engineError, formatDiagnostic } from '../errors.ts'
import { scoreRows } from '../heads/retrieve.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, forward } from '../kit/forward.ts'
import { plan as planOf } from '../kit/plan.ts'
import { decode, dequantize } from '../kit/weights.ts'
import { loadModel } from '../runtime/load.ts'
import { runLogits, type RawLogits } from '../runtime/logits.ts'
import { adapterName } from '../runtime/adapter.ts'
import { softwareAdapter } from './adapter.ts'
import type {
  CommandContext,
  Diagnostic,
  GpuEntryPoint,
  Model,
  ModelInput,
  ModelPlan,
  ParityFile,
  Project,
  Report,
  RunError,
  RunResult,
} from '../types.ts'
import { setPattern } from './dataset.ts'
import { decodeHead, evalInput, scoringTable } from './evaluate.ts'
import { listSetFiles, readExamples, readOptional, sha256 } from './io.ts'
import { loadProject } from './project.ts'
import {
  MODEL_CARD_FILE,
  PARITY_FILE,
  parseParity,
  parseReport,
  renderModelCard,
  REPORT_FILE,
  weightsPath,
} from './report.ts'
import { sameResult } from './same-result.ts'

/** One input parity runs, with where it came from: `dev <file>:<line>` or `edge: <what>`. */
export interface Fixture {
  readonly label: string
  readonly input: ModelInput
}

/** What parity compares: the model, its eval (tolerance and decode) and, for a retrieve head, the table rows. */
export type ParitySubject = Pick<Project, 'model' | 'evaluation'> & Partial<Pick<Project, 'table'>>

/**
 * A WebGPU entry point and the name of the adapter it found. Keep `gpu` referenced while models run on it. Each
 * comparison requests its own adapter from `gpu`, which may not be this one, and names it in `ParityComparison`.
 */
export interface WebGpuEntry {
  readonly gpu: GpuEntryPoint
  readonly adapter: string
}

/** The outcome of one comparison. Passes when `diagnostics` is empty. */
export interface ParityComparison {
  /** The name of the adapter the WGSL side ran on. */
  readonly adapter: string
  readonly fixtures: number
  readonly trainerCpuDiffers: number
  readonly maxDifference: number
  readonly decodeDiffers: number
  readonly diagnostics: readonly Diagnostic[]
}

const words = ['parity', 'check', 'with', 'many', 'small', 'tokens', 'and', '42', 'Words']

/** `count` tokens: letters and digits from a fixed list, separated by spaces. */
function textOf(count: number): string {
  return Array.from({ length: count }, (_, index) => words[index % words.length]).join(' ')
}

/** The built-in edge fixtures: empty text, one token, exactly `max` tokens and more than `max`. */
export function edgeFixtures(max: number): Fixture[] {
  return [
    { label: 'edge: empty text', input: '' },
    { label: 'edge: one token', input: 'parity' },
    { label: `edge: exactly ${max} tokens`, input: textOf(max) },
    { label: `edge: ${max + 3} tokens, more than input.max`, input: textOf(max + 3) },
  ]
}

/** Every dev input, in file and line order, then the edge fixtures. Dev files are read through io.ts. */
export async function parityFixtures(project: Project): Promise<Fixture[]> {
  const fixtures: Fixture[] = []
  for (const file of await listSetFiles(project, setPattern(project, 'dev'))) {
    for (const [index, example] of (await readExamples(project, file)).entries()) {
      fixtures.push({ label: `dev ${file} row ${index + 1}`, input: example.input })
    }
  }
  return [...fixtures, ...edgeFixtures(project.model.input.max)]
}

const installFix =
  'add the `webgpu` package as a devDependency of the model package (`npm install --save-dev webgpu@^0.6.2`) and install a Vulkan driver (on Linux, `apt-get install mesa-vulkan-drivers` for lavapipe)'

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

interface WebGpuModule {
  readonly path: string
  readonly create: (options: string[]) => GPU
}

/** `create` from the `webgpu` package resolved from `dir`, or `PARITY_ADAPTER_MISSING` with the install fix. */
async function importWebgpu(dir: string): Promise<WebGpuModule> {
  let resolved: string
  try {
    resolved = createRequire(join(dir, 'package.json')).resolve('webgpu')
  } catch {
    throw engineError('PARITY_ADAPTER_MISSING', `the \`webgpu\` package does not resolve from ${dir}: ${installFix}`)
  }
  let loaded: unknown
  try {
    loaded = await import(pathToFileURL(resolved).href)
  } catch (error) {
    throw engineError(
      'PARITY_ADAPTER_MISSING',
      `the \`webgpu\` package failed to load (${messageOf(error)}): ${installFix}`,
    )
  }
  if (typeof loaded !== 'object' || loaded === null || !('create' in loaded) || typeof loaded.create !== 'function') {
    throw engineError('PARITY_ADAPTER_MISSING', `the \`webgpu\` package in ${resolved} has no \`create\` export`)
  }
  const { create } = loaded
  return { path: resolved, create: (options) => create(options) }
}

// One Dawn instance per `webgpu` package for the whole process: Dawn crashes when an instance is collected while a
// device it made is still alive.
const instances = new Map<string, GPU>()

/**
 * A fresh adapter from `gpu`, and an entry point that hands out that one adapter once and `null` after, so the WGSL
 * side runs on the adapter parity names and never asks one adapter for a second device. It keeps `gpu` referenced.
 */
async function freshAdapter(gpu: GpuEntryPoint): Promise<{ readonly name: string; readonly entry: GpuEntryPoint }> {
  let adapter: object | null
  try {
    adapter = await gpu.requestAdapter()
  } catch (error) {
    throw engineError('PARITY_ADAPTER_MISSING', `requestAdapter failed (${messageOf(error)}): ${installFix}`)
  }
  if (adapter === null) throw engineError('PARITY_ADAPTER_MISSING', `WebGPU found no adapter: ${installFix}`)
  let unused: object | null = adapter
  const entry = {
    gpu,
    async requestAdapter() {
      const handed = unused
      unused = null
      return handed
    },
  }
  return { name: adapterName(adapter), entry }
}

/** Dawn from the project's `webgpu` package and its adapter, or `PARITY_ADAPTER_MISSING`. */
export async function openWebGpu(dir: string): Promise<WebGpuEntry> {
  const webgpu = await importWebgpu(dir)
  let gpu: GPU
  let adapter: GPUAdapter | null
  try {
    gpu = instances.get(webgpu.path) ?? webgpu.create([])
    instances.set(webgpu.path, gpu)
    adapter = await gpu.requestAdapter()
  } catch (error) {
    throw engineError('PARITY_ADAPTER_MISSING', `WebGPU failed to start (${messageOf(error)}): ${installFix}`)
  }
  if (adapter === null) throw engineError('PARITY_ADAPTER_MISSING', `WebGPU found no adapter: ${installFix}`)
  return { gpu, adapter: adapterName(adapter) }
}

function bitwiseEqual(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false
  const left = new Uint32Array(a.buffer, a.byteOffset, a.length)
  const right = new Uint32Array(b.buffer, b.byteOffset, b.length)
  return left.every((bits, index) => bits === right[index])
}

function allFinite(values: Float32Array): boolean {
  return values.every((value) => Number.isFinite(value))
}

function runFailed(side: string, fixture: Fixture, error: RunError): never {
  throw engineError(error.code, `${side} on ${fixture.label}: ${error.message}`)
}

function counted(count: number, total: number, what: string, first: string | undefined): string {
  return `${what} on ${count} of ${total} fixtures, first on ${first ?? 'none'}`
}

/**
 * Compares the trainer's forward pass with `loadModel` on the CPU (bitwise) and the CPU with WebGPU (decoded result
 * and logits within `evaluation.parity.tolerance`) on every fixture. `gpuBytes` defaults to `bytes`; tests pass other
 * weights to prove the comparison fails.
 */
export async function compareParity(
  subject: ParitySubject,
  bytes: Uint8Array,
  fixtures: readonly Fixture[],
  webgpu: WebGpuEntry,
  gpuBytes: Uint8Array = bytes,
): Promise<ParityComparison> {
  const modelPlan = planOf(subject.model)
  const weights = dequantize(decode(bytes), modelPlan)
  const encoded = scoringTable(subject, modelPlan, weights)
  const table = subject.table === undefined ? {} : { table: subject.table }
  const definition = subject.model
  const adapter = await freshAdapter(webgpu.gpu)
  const cpu = await loadModel(bytes, { backend: 'cpu', definition, ...table })
  const gpu = await loadModel(gpuBytes, { backend: 'webgpu', definition, gpu: adapter.entry, ...table })
  // Both models are destroyed on a pass and on a failure, so no GPU device outlives the comparison.
  try {
    return {
      adapter: adapter.name,
      ...(await compareLoaded(subject, { cpu, gpu }, modelPlan, weights, encoded, fixtures)),
    }
  } finally {
    await Promise.all([cpu.destroy(), gpu.destroy()])
  }
}

/** Fixtures queued onto WebGPU together so overlapping runs share submits while bounding live logit buffers. */
const PARITY_BATCH_SIZE = 128

async function compareLoaded(
  subject: ParitySubject,
  models: { readonly cpu: Model; readonly gpu: Model },
  modelPlan: ModelPlan,
  weights: Float32Array,
  encoded: ReturnType<typeof scoringTable>,
  fixtures: readonly Fixture[],
): Promise<Omit<ParityComparison, 'adapter'>> {
  const { cpu, gpu } = models
  const { tolerance } = subject.evaluation.parity
  const head = modelPlan.definition.head
  const perInputHead = head.kind === 'pooled' || head.kind === 'retrieve'
  // decode gets each fixture's input as evaluate.ts hands it: the text for a model without flag rows.
  const userDecode = subject.evaluation.decode
  const input = evalInput(subject.model)
  const rowsBuf = new Int32Array(modelPlan.maxTokens * modelPlan.slots)
  const trainerScratch = createForwardScratch(modelPlan)
  const scoreBuf = encoded === undefined ? undefined : new Float32Array(encoded.rows)
  let trainerCpuDiffers = 0
  let firstTrainerCpu: string | undefined
  let nonFinite = 0
  let firstNonFinite: string | undefined
  let decodeDiffers = 0
  let firstDecode: string | undefined
  let maxDifference = 0
  let worst: string | undefined
  for (let start = 0; start < fixtures.length; start += PARITY_BATCH_SIZE) {
    const chunk = fixtures.slice(start, start + PARITY_BATCH_SIZE)
    // Start every WebGPU run of the chunk before awaiting the CPU pass so the batcher packs them into shared submits
    // and the GPU computes while the CPU runs the trainer and CPU runtime.
    const gpuBatch = Promise.all(chunk.map((fixture) => runLogits(gpu, fixture.input)))
    const cpuResults: RunResult<RawLogits>[] = []
    const trainerMatchesCpu: boolean[] = []
    for (const fixture of chunk) {
      const cpuResult = await runLogits(cpu, fixture.input)
      cpuResults.push(cpuResult)
      if (cpuResult[0] !== undefined) {
        trainerMatchesCpu.push(false)
        continue
      }
      const rows = featurize(modelPlan.definition.input, fixture.input, rowsBuf)
      const tower = forward(modelPlan, weights, rows.rows, rows.count, undefined, undefined, trainerScratch)
      const trainer =
        encoded === undefined
          ? tower.subarray(0, perInputHead ? modelPlan.outWidth : rows.count * modelPlan.outWidth)
          : scoreRows(tower, encoded.vectors, encoded.rows, encoded.size, scoreBuf)
      trainerMatchesCpu.push(bitwiseEqual(trainer, cpuResult[1].logits))
    }
    const gpuResults = await gpuBatch

    for (const [index, fixture] of chunk.entries()) {
      const cpuResult = cpuResults[index]
      const gpuResult = gpuResults[index]
      if (cpuResult === undefined || gpuResult === undefined) continue
      const [cpuError, cpuRaw] = cpuResult
      if (cpuError) runFailed('the CPU runtime', fixture, cpuError)
      const [gpuError, gpuRaw] = gpuResult
      if (gpuError) runFailed('the WebGPU runtime', fixture, gpuError)

      if (!trainerMatchesCpu[index]) {
        trainerCpuDiffers++
        firstTrainerCpu ??= fixture.label
      }
      const cpuLogits = cpuRaw.logits
      const gpuLogits = gpuRaw.logits
      if (!allFinite(cpuLogits) || !allFinite(gpuLogits) || cpuLogits.length !== gpuLogits.length) {
        nonFinite++
        firstNonFinite ??= fixture.label
        // A run refuses to decode a non-finite logit (`RUN_OUTPUT_NONFINITE`); the count above reports it.
        continue
      }
      for (let i = 0; i < cpuLogits.length; i++) {
        const difference = Math.abs((cpuLogits[i] ?? Number.NaN) - (gpuLogits[i] ?? Number.NaN))
        if (difference > maxDifference) {
          maxDifference = difference
          worst = fixture.label
        }
      }

      const cpuOut = decodeHead(head, cpuLogits, cpuRaw.count, encoded)
      const gpuOut = decodeHead(head, gpuLogits, gpuRaw.count, encoded)
      const decoded = (output: unknown) =>
        userDecode === undefined ? output : userDecode(output, input(fixture.input))
      if (!sameResult(decoded(cpuOut), decoded(gpuOut), tolerance)) {
        decodeDiffers++
        firstDecode ??= fixture.label
      }
    }
  }

  const total = fixtures.length
  const diagnostics: Diagnostic[] = []
  if (trainerCpuDiffers > 0) {
    diagnostics.push(
      diagnostic(
        'PARITY_TOLERANCE_EXCEEDED',
        counted(
          trainerCpuDiffers,
          total,
          'the trainer and CPU logits are not bitwise identical (tolerance 0, they share the forward pass)',
          firstTrainerCpu,
        ),
      ),
    )
  }
  if (nonFinite > 0) {
    diagnostics.push(
      diagnostic(
        'PARITY_TOLERANCE_EXCEEDED',
        counted(
          nonFinite,
          total,
          'a CPU or WGSL logit is not finite, or the two have different lengths',
          firstNonFinite,
        ),
      ),
    )
  }
  if (maxDifference > tolerance) {
    diagnostics.push(
      diagnostic(
        'PARITY_TOLERANCE_EXCEEDED',
        `the largest CPU and WGSL logit difference is ${maxDifference.toExponential(2)}, above parity.tolerance ${tolerance.toExponential(2)}, on ${worst ?? 'none'}`,
      ),
    )
  }
  if (decodeDiffers > 0) {
    diagnostics.push(
      diagnostic(
        'PARITY_DECODE_DIFFERS',
        counted(decodeDiffers, total, 'the CPU and WGSL results decode differently', firstDecode),
      ),
    )
  }
  return { fixtures: total, trainerCpuDiffers, maxDifference, decodeDiffers, diagnostics }
}

async function readReport(dir: string): Promise<Report> {
  const bytes = await readOptional(join(dir, REPORT_FILE))
  if (bytes === undefined) {
    throw engineError('VERIFY_REPORT_INVALID', `${REPORT_FILE} does not exist; nothing was promoted`, {
      file: REPORT_FILE,
    })
  }
  return parseReport(new TextDecoder().decode(bytes))
}

/** The promoted weights, or `VERIFY_WEIGHTS_CHANGED` when they are missing or are not the ones the report names. */
async function readPromoted(dir: string, report: Report): Promise<Uint8Array> {
  const path = weightsPath(report.name)
  const bytes = await readOptional(join(dir, path))
  if (bytes === undefined) {
    throw engineError('VERIFY_WEIGHTS_CHANGED', `${path} does not exist, and ${REPORT_FILE} names it`, { file: path })
  }
  if (sha256(bytes) !== report.weights.sha256) {
    throw engineError('VERIFY_WEIGHTS_CHANGED', `${path} does not have the SHA-256 that ${REPORT_FILE} records`, {
      file: path,
    })
  }
  return bytes
}

/** `parity.json` text. Two-space JSON, as the repository formatter keeps it. */
export function parityText(parity: ParityFile): string {
  return `${JSON.stringify(parity, null, 2)}\n`
}

/** Whether two parity files say the same thing apart from the date. */
function sameApartFromDate(a: ParityFile, b: ParityFile): boolean {
  return parityText({ ...a, date: '' }) === parityText({ ...b, date: '' })
}

async function writeIfChanged(path: string, text: string): Promise<void> {
  const before = await readOptional(path)
  if (before !== undefined && new TextDecoder().decode(before) === text) return
  await writeFile(path, text)
}

/**
 * Compares backends on the promoted weights and writes `parity.json` and `MODEL_CARD.md`. Exit 1 on any difference.
 * On an adapter that `softwareAdapter` does not name, the CPU and WGSL result is also the real GPU result. The
 * adapter is the one the comparison ran on, not the one `open` found. Tests inject `open` to choose the entry point.
 */
export async function runParity(
  ctx: CommandContext,
  open: (dir: string) => Promise<WebGpuEntry> = openWebGpu,
): Promise<number> {
  const project = await loadProject(ctx.dir)
  const report = await readReport(project.dir)
  const bytes = await readPromoted(project.dir, report)
  const fixtures = await parityFixtures(project)
  const webgpu = await open(project.dir)
  const result = await compareParity(project, bytes, fixtures, webgpu)
  const { tolerance } = project.evaluation.parity
  const edges = edgeFixtures(project.model.input.max).length
  ctx.print(`weights: ${weightsPath(report.name)} (SHA-256 ${report.weights.sha256})`)
  ctx.print(
    `fixtures: ${result.fixtures} (${result.fixtures - edges} dev inputs and ${edges} edge inputs; the test set is never read)`,
  )
  ctx.print(
    `trainer and CPU: ${result.trainerCpuDiffers === 0 ? 'identical' : `differ on ${result.trainerCpuDiffers}`} on ${result.fixtures} fixtures`,
  )
  const wgsl = `largest logit difference ${result.maxDifference.toExponential(2)} (tolerance ${tolerance.toExponential(2)}), decoded results differ on ${result.decodeDiffers} of ${result.fixtures} fixtures`
  ctx.print(`CPU and WGSL on ${result.adapter}: ${wgsl}`)
  const software = softwareAdapter(result.adapter)
  const realGpu = software === undefined ? `${result.adapter}: ${wgsl}` : 'not run'
  ctx.print(
    software === undefined
      ? `real GPU: ${realGpu}, real browser: not run`
      : `real GPU: not run (${result.adapter} is a ${software}), real browser: not run`,
  )
  if (result.diagnostics.length > 0) {
    for (const entry of result.diagnostics) ctx.printError(formatDiagnostic(entry))
    return 1
  }

  const measured: ParityFile = {
    date: new Date().toISOString(),
    weights: report.weights.sha256,
    adapter: result.adapter,
    tolerance,
    fixtures: result.fixtures,
    trainerCpu: 'identical',
    maxDifference: result.maxDifference,
    decodeDiffers: result.decodeDiffers,
    realGpu,
  }
  const previousBytes = await readOptional(join(project.dir, PARITY_FILE))
  const previous = previousBytes === undefined ? null : parseParity(new TextDecoder().decode(previousBytes))
  const parity = previous !== null && sameApartFromDate(previous, measured) ? previous : measured
  // A file that says the same keeps its bytes, an old `realBrowser` field included, so a rerun changes nothing.
  if (parity === measured) await writeIfChanged(join(project.dir, PARITY_FILE), parityText(parity))
  await writeIfChanged(join(project.dir, MODEL_CARD_FILE), renderModelCard(report, parity, project.model))
  ctx.print(parity === measured ? `wrote ${PARITY_FILE} and ${MODEL_CARD_FILE}` : `${PARITY_FILE} unchanged`)
  return 0
}
