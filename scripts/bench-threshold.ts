// `node scripts/bench-threshold.ts`: measures AUTO_WEBGPU_MIN_MACS (SPEC.md section 9, Backend rules).
// One fixed sweep over model widths and token counts, run on the CPU and on WebGPU through `loadModel`, with Dawn
// (the `webgpu` package) as the WebGPU entry point. Warm runs, then the median latency of RUNS timed runs per cell.
// The whole sweep runs SWEEPS times, and each cell takes the median of its SWEEPS medians, so one burst of load from
// other jobs moves no cell on its own. The threshold is the smallest multiply-add count (macsPerToken * tokens) from which WebGPU beats the CPU in every
// measured cell; when no such count exists the threshold is the largest count measured. The sweep is fixed: do not
// retune it to move the result. Writes docs/measurements/auto-threshold.json and auto-threshold.md.

import { spawnSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { availableParallelism, cpus, loadavg } from 'node:os'
import { join, resolve } from 'node:path'
import { create } from 'webgpu'
import { defineModel } from '../src/define.ts'
import { createRandom } from '../src/kit/rng.ts'
import { plan } from '../src/kit/plan.ts'
import { quantizeInto } from '../src/kit/quant.ts'
import { encode, toWeightsFile } from '../src/kit/weights.ts'
import { loadModel } from '../src/runtime/load.ts'
import type { Model, ModelDefinition } from '../src/types.ts'

const WIDTHS = [8, 16, 32, 64, 128, 256] as const
const TOKENS = [1, 4, 16, 64, 256] as const
const WARM_RUNS = 5
const RUNS = 15
const SWEEPS = 5
const MAX_TOKENS = 256

const repo = resolve(import.meta.dirname, '..')
const outDir = join(repo, 'docs/measurements')

/** A tag model of the catalog's usual shape at one width: embed, conv, biScan, dense, tag. */
function benchModel(width: number): ModelDefinition {
  return defineModel({
    name: `bench-${width}`,
    input: {
      kind: 'tokens',
      max: MAX_TOKENS,
      rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 256, k: 2 }],
    },
    net: [
      { kind: 'embed', size: width },
      { kind: 'conv', taps: 5 },
      { kind: 'biScan', size: width / 2 },
      { kind: 'dense', size: width, activation: 'tanh' },
    ],
    head: { kind: 'tag', labels: ['a', 'b', 'c', 'd', 'e'] },
    quant: { kind: 'int6', qatFrom: 0.7 },
    budgets: { brotliBytes: 10_000_000, macsPerToken: 10_000_000 },
  })
}

function weightsFor(definition: ModelDefinition): Uint8Array {
  const modelPlan = plan(definition)
  const random = createRandom(7)
  const raw = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.5)
  const weights = new Float32Array(modelPlan.size)
  quantizeInto(modelPlan, raw, weights)
  return encode(toWeightsFile(modelPlan, weights))
}

const words = ['how', 'many', 'feet', 'in', 'miles', 'to', 'pounds', 'cups', 'into', 'litre', 'kilo', 'yard']

/** A text of exactly `tokens` tokens: letter-only words separated by spaces. */
function textOf(tokens: number): string {
  return Array.from({ length: tokens }, (_, k) => words[k % words.length]).join(' ')
}

function median(values: readonly number[]): number {
  const sorted = values.toSorted((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? (sorted[middle] ?? 0) : ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2
}

/** Median milliseconds of one `run`, after warm runs. Fails when the run errors or ran on another backend. */
async function measure(model: Model, text: string, backend: 'cpu' | 'webgpu'): Promise<number> {
  const once = async (): Promise<number> => {
    const started = performance.now()
    const [error] = await model.run(text)
    const ms = performance.now() - started
    if (error) throw new Error(`${backend} run failed: ${error.code}: ${error.message}`)
    return ms
  }
  for (let k = 0; k < WARM_RUNS; k++) await once()
  const times: number[] = []
  for (let k = 0; k < RUNS; k++) times.push(await once())
  const ran = model.inspect().backend
  if (ran !== backend) throw new Error(`asked for ${backend}, ran on ${ran}`)
  return median(times)
}

interface Row {
  readonly width: number
  readonly macsPerToken: number
  readonly tokens: number
  readonly macs: number
  /** Median over the sweeps of each sweep's median. */
  readonly cpuMs: number
  readonly webgpuMs: number
  /** Each sweep's median, in sweep order. */
  readonly cpuMsBySweep: readonly number[]
  readonly webgpuMsBySweep: readonly number[]
}

/** Smallest measured `macs` from which WebGPU is faster in every row, or undefined when no such count exists. */
function threshold(rows: readonly Row[]): number | undefined {
  const counts = [...new Set(rows.map((row) => row.macs))].toSorted((a, b) => a - b)
  return counts.find((count) => rows.every((row) => row.macs < count || row.webgpuMs < row.cpuMs))
}

function round(ms: number): number {
  return Math.round(ms * 1000) / 1000
}

// Kept referenced for the whole run: Dawn crashes when its instance is collected.
const gpu = create([])
const adapter = await gpu.requestAdapter()
if (!adapter) {
  throw new Error(
    'WebGPU found no adapter. On Linux without a GPU install Mesa lavapipe: apt-get install mesa-vulkan-drivers',
  )
}
const adapterName = [adapter.info.vendor, adapter.info.architecture, adapter.info.description].filter(Boolean).join(' ')
interface Cell {
  readonly width: number
  readonly macsPerToken: number
  readonly tokens: number
  readonly cpu: Model
  readonly webgpu: Model
  readonly cpuMs: number[]
  readonly webgpuMs: number[]
}

const loadStart = loadavg()
const cells: Cell[] = []
for (const width of WIDTHS) {
  const definition = benchModel(width)
  const bytes = weightsFor(definition)
  const macsPerToken = plan(definition).macsPerToken
  const cpu = await loadModel(bytes, { backend: 'cpu' })
  const webgpu = await loadModel(bytes, { backend: 'webgpu', gpu })
  for (const tokens of TOKENS) cells.push({ width, macsPerToken, tokens, cpu, webgpu, cpuMs: [], webgpuMs: [] })
}

const loadBySweep: number[][] = []
for (let sweep = 1; sweep <= SWEEPS; sweep++) {
  for (const cell of cells) {
    const text = textOf(cell.tokens)
    cell.cpuMs.push(round(await measure(cell.cpu, text, 'cpu')))
    cell.webgpuMs.push(round(await measure(cell.webgpu, text, 'webgpu')))
    console.log(
      `sweep ${sweep}/${SWEEPS}, width ${cell.width}, ${cell.tokens} tokens, ${cell.macsPerToken * cell.tokens} multiply-adds: cpu ${cell.cpuMs.at(-1)} ms, webgpu ${cell.webgpuMs.at(-1)} ms`,
    )
  }
  loadBySweep.push(loadavg().map(round))
}

const rows: Row[] = cells.map((cell) => ({
  width: cell.width,
  macsPerToken: cell.macsPerToken,
  tokens: cell.tokens,
  macs: cell.macsPerToken * cell.tokens,
  cpuMs: round(median(cell.cpuMs)),
  webgpuMs: round(median(cell.webgpuMs)),
  cpuMsBySweep: cell.cpuMs,
  webgpuMsBySweep: cell.webgpuMs,
}))

const loadEnd = loadavg()
const measured = threshold(rows)
const largest = Math.max(...rows.map((row) => row.macs))
const chosen = measured ?? largest
const rule =
  measured === undefined
    ? 'WebGPU did not beat the CPU from any multiply-add count up to the largest measured, so the threshold is the largest multiply-add count measured'
    : 'the smallest multiply-add count from which WebGPU beat the CPU in every measured cell'

const result = {
  chosen,
  rule,
  cpuWinsAtLargest: measured === undefined,
  adapter: adapterName,
  adapterKind: 'software adapter (llvmpipe)',
  realGpu: 'not run',
  realBrowser: 'not run',
  cpu: cpus()[0]?.model ?? 'unknown',
  cores: availableParallelism(),
  node: process.version,
  date: new Date().toISOString(),
  loadAverage: { start: loadStart.map(round), afterEachSweep: loadBySweep, end: loadEnd.map(round) },
  sweep: {
    widths: WIDTHS,
    tokens: TOKENS,
    maxTokens: MAX_TOKENS,
    warmRuns: WARM_RUNS,
    runs: RUNS,
    sweeps: SWEEPS,
    statistic: 'median of the per-sweep medians',
  },
  rows,
}

const belowWins = rows.filter((row) => row.macs < chosen && row.webgpuMs < row.cpuMs).length
const crossover =
  belowWins === 0
    ? 'No cell below the threshold ran faster on WebGPU.'
    : `${belowWins} ${belowWins === 1 ? 'cell' : 'cells'} below the threshold ran faster on WebGPU, but a larger cell went back to the CPU, so the crossover is not monotonic on this machine and the rule waits until every larger cell agrees.`

const table = [
  '| Width | Multiply-adds per token | Tokens | Multiply-adds | CPU ms | WebGPU ms | Faster | CPU ms by sweep | WebGPU ms by sweep |',
  '| ----: | ----------------------: | -----: | ------------: | -----: | --------: | ------ | --------------- | ------------------ |',
  ...rows.map(
    (row) =>
      `| ${row.width} | ${row.macsPerToken} | ${row.tokens} | ${row.macs} | ${row.cpuMs} | ${row.webgpuMs} | ${row.webgpuMs < row.cpuMs ? 'WebGPU' : 'CPU'} | ${row.cpuMsBySweep.join(', ')} | ${row.webgpuMsBySweep.join(', ')} |`,
  ),
]

const markdown = `# Auto threshold measurement

Generated by \`node scripts/bench-threshold.ts\` on ${result.date}. Do not edit by hand; rerun the script.

\`AUTO_WEBGPU_MIN_MACS = ${chosen}\` (\`src/runtime/auto.ts\`, SPEC.md section 9). Rule: ${rule}. ${crossover}

Measured on a software adapter (llvmpipe) on a shared ${result.cores}-core VM under load from other jobs. Real GPU: not run. Real browser: not run. The number is a placeholder for real devices.

| Field | Value |
| ----- | ----- |
| Adapter | ${adapterName} |
| CPU | ${result.cpu}, ${result.cores} cores visible |
| Node | ${result.node} |
| Date | ${result.date} |
| Load average at start (1, 5, 15 min) | ${result.loadAverage.start.join(', ')} |
${loadBySweep.map((load, index) => `| Load average after sweep ${index + 1} (1, 5, 15 min) | ${load.join(', ')} |`).join('\n')}
| Load average at end (1, 5, 15 min) | ${result.loadAverage.end.join(', ')} |

Sweep, fixed before measuring: tag models of widths ${WIDTHS.join(', ')} (embed width, conv 5 taps, biScan width / 2 per direction, dense width tanh, tag head of 5 labels, \`input.max\` ${MAX_TOKENS}), inputs of ${TOKENS.join(', ')} tokens, each run through \`loadModel\` with \`backend: 'cpu'\` and \`backend: 'webgpu'\` (Dawn, the \`webgpu\` package). Per cell and sweep: ${WARM_RUNS} warm runs, then the median of ${RUNS} timed runs of \`model.run(text)\`, featurizing and decoding included. The whole sweep ran ${SWEEPS} times in a row; each cell below is the median of its ${SWEEPS} sweep medians, and the last two columns list them in sweep order.

${table.join('\n')}
`

const outputs = [join(outDir, 'auto-threshold.json'), join(outDir, 'auto-threshold.md')] as const
writeFileSync(outputs[0], `${JSON.stringify(result, null, 2)}\n`)
writeFileSync(outputs[1], markdown)
// The repository formatter owns the layout of committed files, so `pnpm check` passes on a fresh run.
const formatted = spawnSync('pnpm', ['exec', 'vp', 'fmt', ...outputs], { cwd: repo, stdio: 'inherit' })
if (formatted.status !== 0) throw new Error(`vp fmt exited ${formatted.status} on the measurement files`)
console.log(`AUTO_WEBGPU_MIN_MACS = ${chosen} (${rule})`)
