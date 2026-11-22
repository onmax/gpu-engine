// `gpu-engine loop`: level 1 scan, data step, train, dev table, gate, candidate, one try (SPEC.md section 6, Loop).
// Owner: H3. The test set is only digested by the data step; nothing here reads it.

import { execFile } from 'node:child_process'
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { engineError, formatDiagnostic } from '../errors.ts'
import { plan as planOf } from '../kit/plan.ts'
import { decode, dequantize, encode, toWeightsFile } from '../kit/weights.ts'
import { train } from '../train/trainer.ts'
import type {
  CommandContext,
  Diagnostic,
  Example,
  ModelPlan,
  Project,
  ScoreTable,
  SetKind,
  TrainResult,
} from '../types.ts'
import { LOCK_KINDS, runDataStep, SET_KINDS } from './dataset.ts'
import type { DataLock, LockKind, SetExamples } from './dataset.ts'
import { evaluate, meanScore, modelScores, scoreExamples } from './evaluate.ts'
import { brotliSize, formatGateLine, gateLines, gatePasses, readGateFile } from './gate.ts'
import { loadProject } from './project.ts'
import { scanTestReferences } from './sealed.ts'
import { appendTry, markLastTry } from './tries.ts'

/** Gitignored working folder of a package: the candidate and every seed's checkpoints. */
export const WORK_DIR = '.gpu-engine'
export const CANDIDATE_WEIGHTS = `${WORK_DIR}/candidate.bin`
export const CANDIDATE_FILE = `${WORK_DIR}/candidate.json`
const CHECKPOINT_DIR = `${WORK_DIR}/checkpoints`

/** `candidate.json`: what the candidate was trained from and how it scored on dev. */
export interface Candidate {
  readonly at: string
  readonly commit: string
  readonly dirty: boolean
  /** Definition hash, as in the weights file header. */
  readonly definition: string
  /** SHA-256 of every data file in `data.lock.json`, per set kind, and of a retrieve head's `table`. */
  readonly data: Readonly<Record<SetKind, Readonly<Record<string, string>>>> & {
    readonly table?: Readonly<Record<string, string>>
  }
  readonly seeds: readonly number[]
  readonly seed: number
  readonly checkpoint: TrainResult['checkpoint']
  readonly steps: number
  readonly trainSeconds: number
  readonly stoppedBy: TrainResult['stoppedBy']
  readonly devBySeed: Readonly<Record<string, number>>
  readonly dev: ScoreTable
  readonly devScore: number
  readonly devSpread: number
  readonly brotliBytes: number
  readonly macsPerToken: number
}

const run = promisify(execFile)

/** The HEAD commit and whether the working tree has uncommitted changes; `none` outside a repository. */
async function gitState(dir: string): Promise<{ readonly commit: string; readonly dirty: boolean }> {
  try {
    const head = await run('git', ['rev-parse', 'HEAD'], { cwd: dir })
    const status = await run('git', ['status', '--porcelain'], { cwd: dir })
    return { commit: head.stdout.trim(), dirty: status.stdout.trim() !== '' }
  } catch {
    return { commit: 'none', dirty: false }
  }
}

/** The data hashes a candidate records: every file of every set in the lock, and the table when it has one. */
export function lockHashes(lock: DataLock): Candidate['data'] {
  const entry = (kind: LockKind) =>
    Object.fromEntries(Object.entries(lock[kind]?.files ?? {}).map(([file, { sha256 }]) => [file, sha256]))
  const sets = { train: entry('train'), dev: entry('dev'), test: entry('test') }
  return lock.table === undefined ? sets : { ...sets, table: entry('table') }
}

/** Why a candidate no longer matches the package, or `undefined` when it is fresh. */
export function staleReason(candidate: Candidate, definition: string, data: Candidate['data']): string | undefined {
  if (candidate.definition !== definition) {
    return `the candidate was trained from definition ${candidate.definition}, the model file now hashes to ${definition}`
  }
  const changed = LOCK_KINDS.filter((kind) => JSON.stringify(candidate.data[kind]) !== JSON.stringify(data[kind]))
  return changed.length === 0 ? undefined : `the ${changed.join(', ')} data changed after the candidate was trained`
}

function isCandidate(value: unknown): value is Candidate {
  return (
    typeof value === 'object' &&
    value !== null &&
    'definition' in value &&
    typeof value.definition === 'string' &&
    'data' in value &&
    typeof value.data === 'object' &&
    value.data !== null
  )
}

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

/** The candidate's metadata and weights, or `PROMOTE_CANDIDATE_MISSING`. */
export async function readCandidate(
  project: Pick<Project, 'dir'>,
): Promise<{ readonly candidate: Candidate; readonly bytes: Uint8Array }> {
  try {
    const text = await readFile(join(project.dir, CANDIDATE_FILE), 'utf8')
    const bytes = await readFile(join(project.dir, CANDIDATE_WEIGHTS))
    const candidate: unknown = JSON.parse(text)
    if (!isCandidate(candidate))
      throw new TypeError(`${CANDIDATE_FILE} is not a candidate; run \`gpu-engine loop\` again`)
    return { candidate, bytes }
  } catch (error) {
    if (isMissingFile(error)) {
      throw engineError('PROMOTE_CANDIDATE_MISSING', `${CANDIDATE_FILE} or ${CANDIDATE_WEIGHTS} does not exist`)
    }
    throw error
  }
}

async function writeCandidate(
  project: Project,
  result: TrainResult,
  candidate: Candidate,
  bytes: Uint8Array,
): Promise<void> {
  await rm(join(project.dir, CHECKPOINT_DIR), { recursive: true, force: true })
  await mkdir(join(project.dir, CHECKPOINT_DIR), { recursive: true })
  for (const seedRun of result.runs) {
    for (const kind of ['best', 'last'] as const) {
      const weights = encode(toWeightsFile(result.plan, seedRun[kind].weights))
      await writeFile(join(project.dir, CHECKPOINT_DIR, `seed-${seedRun.seed}-${kind}.bin`), weights)
    }
  }
  await writeFile(join(project.dir, CANDIDATE_WEIGHTS), bytes)
  await writeFile(join(project.dir, CANDIDATE_FILE), `${JSON.stringify(candidate, null, 2)}\n`)
}

const score = (value: number) => value.toFixed(3)

/** The score table as printed: one column per set, rows for the model, each baseline and the oracle. */
export function formatTable(split: string, table: ScoreTable, baselines: readonly string[]): string[] {
  const sets = Object.keys(table)
  const rows: [string, (scores: ScoreTable[string]) => number][] = [
    ['model', (scores) => scores.model],
    ...baselines.map((name): [string, (scores: ScoreTable[string]) => number] => [
      `baseline ${name}`,
      (scores) => scores.baselines[name] ?? Number.NaN,
    ]),
    ['oracle', (scores) => scores.oracle],
  ]
  const headers = sets.map((set) => `${set} (${table[set]?.examples ?? 0})`)
  const first = Math.max(split.length, ...rows.map(([label]) => label.length))
  const widths = headers.map((header) => Math.max(header.length, 5))
  const line = (label: string, cells: readonly string[]) =>
    [label.padEnd(first), ...cells.map((cell, index) => cell.padStart(widths[index] ?? 5))].join('  ')
  return [
    line(split, headers),
    ...rows.map(([label, pick]) =>
      line(
        label,
        sets.map((set) => score(pick(table[set] ?? emptyScores))),
      ),
    ),
  ]
}

const emptyScores: ScoreTable[string] = { examples: 0, model: Number.NaN, baselines: {}, oracle: Number.NaN }

function concat(sets: SetExamples): Example[] {
  return Object.values(sets).flat()
}

/** Prints every diagnostic and returns whether there was any. */
function reported(ctx: CommandContext, found: readonly Diagnostic[]): boolean {
  for (const entry of found) ctx.printError(formatDiagnostic(entry))
  return found.length > 0
}

function spread(devBySeed: Readonly<Record<string, number>>): number {
  const scores = Object.values(devBySeed)
  return scores.length === 0 ? 0 : Math.max(...scores) - Math.min(...scores)
}

async function listMisses(ctx: CommandContext, project: Project, modelPlan: ModelPlan): Promise<number> {
  const { candidate, bytes } = await readCandidate(project)
  const step = await runDataStep(ctx, project)
  if (reported(ctx, step.diagnostics)) return 1
  const stale = staleReason(candidate, modelPlan.hash, lockHashes(step.lock))
  if (stale !== undefined) throw engineError('PROMOTE_CANDIDATE_STALE', stale)
  const dev = step.examples.dev
  const only = typeof ctx.flags.set === 'string' ? ctx.flags.set : undefined
  if (only !== undefined && !Object.hasOwn(dev, only)) {
    throw engineError(
      'CLI_FLAG_INVALID',
      `--set ${only} is not a dev set; the dev sets are ${Object.keys(dev).join(', ')}`,
    )
  }
  const weights = dequantize(decode(bytes), modelPlan)
  let misses = 0
  for (const [set, examples] of Object.entries(dev)) {
    if (only !== undefined && set !== only) continue
    for (const [index, scored] of scoreExamples(project, modelPlan, weights, set, examples).entries()) {
      if (scored.model >= scored.oracle) continue
      misses++
      const input = JSON.stringify(examples[index]?.input)
      const expected = JSON.stringify(scored.reference)
      ctx.print(
        `dev ${set} row ${index + 1}: input ${input} expected ${expected} got ${JSON.stringify(scored.predicted)}`,
      )
    }
  }
  ctx.print(`${misses} dev ${misses === 1 ? 'miss' : 'misses'}`)
  return 0
}

/** Runs one try, with `--fail` lists the candidate's dev misses, or with `--mark` marks the last try. */
export async function runLoop(ctx: CommandContext): Promise<number> {
  const mark = ctx.flags.mark
  if (mark === 'kept' || mark === 'dropped') {
    const others = Object.keys(ctx.flags).filter((flag) => flag !== 'mark' && flag !== 'dir')
    if (others.length > 0) {
      throw engineError('CLI_FLAG_INVALID', `--mark takes no other loop flag but --dir; got --${others.join(', --')}`)
    }
    const row = await markLastTry({ dir: ctx.dir }, mark)
    ctx.print(`try: marked the last try (${row.at}, dev ${score(row.devScore)}) ${mark}`)
    return 0
  }
  const project = await loadProject(ctx.dir)
  const modelPlan = planOf(project.model)
  if (reported(ctx, await scanTestReferences(project.dir))) return 1
  if (ctx.flags.fail === true) return listMisses(ctx, project, modelPlan)

  const step = await runDataStep(ctx, project)
  if (reported(ctx, step.diagnostics)) return 1
  for (const file of step.written) ctx.print(`data: wrote ${file}`)

  const options = project.evaluation.train
  const dev = step.examples.dev
  const result = await train(
    project.model,
    { train: concat(step.examples.train), dev: concat(dev), ...(project.table ? { table: project.table } : {}) },
    options,
    (model) => meanScore(modelScores(project, model.plan, model.weights, dev)),
  )
  const bytes = encode(toWeightsFile(result.plan, result.weights))
  const table = evaluate(project, result.weights, dev)
  const devScores = Object.fromEntries(Object.entries(table).map(([set, scores]) => [set, scores.model]))
  const devSpread = spread(result.devBySeed)
  const brotliBytes = brotliSize(bytes)
  const data = lockHashes(step.lock)

  const gate = await readGateFile(project)
  const lines = gateLines({
    noise: project.evaluation.gate.noise,
    budgets: project.model.budgets,
    promoted: gate.promoted,
    scores: { dev: table },
    spread: devSpread,
    brotliBytes,
    macsPerToken: modelPlan.macsPerToken,
    data: { files: SET_KINDS.reduce((count, kind) => count + Object.keys(data[kind]).length, 0), changed: [] },
  })
  const pass = gatePasses(lines)
  const { commit, dirty } = await gitState(project.dir)
  const at = new Date().toISOString()
  const candidate: Candidate = {
    at,
    commit,
    dirty,
    definition: modelPlan.hash,
    data,
    seeds: options.seeds,
    seed: result.seed,
    checkpoint: result.checkpoint,
    steps: result.steps,
    trainSeconds: result.seconds,
    stoppedBy: result.stoppedBy,
    devBySeed: result.devBySeed,
    dev: table,
    devScore: meanScore(devScores),
    devSpread,
    brotliBytes,
    macsPerToken: modelPlan.macsPerToken,
  }
  await writeCandidate(project, result, candidate, bytes)

  const seconds = result.seconds.toFixed(1)
  ctx.print(
    `train: seeds ${options.seeds.join(', ')}; chose seed ${result.seed} (${result.checkpoint} checkpoint, ${result.steps} steps); ${seconds} s, stopped by ${result.stoppedBy}`,
  )
  for (const [seed, value] of Object.entries(result.devBySeed)) ctx.print(`  seed ${seed}: best dev ${score(value)}`)
  ctx.print('')
  for (const line of formatTable('dev', table, Object.keys(project.evaluation.baselines))) ctx.print(line)
  ctx.print('')
  for (const line of lines) ctx.print(formatGateLine(line))
  ctx.print('')
  ctx.print(`candidate: ${CANDIDATE_WEIGHTS} (dev ${score(candidate.devScore)}, ${brotliBytes} Brotli bytes)`)

  await appendTry(project, {
    at,
    commit,
    dirty,
    idea: typeof ctx.flags.log === 'string' ? ctx.flags.log : '',
    status: ctx.flags.status === 'kept' || ctx.flags.status === 'dropped' ? ctx.flags.status : null,
    definition: modelPlan.hash,
    seeds: options.seeds,
    dev: devScores,
    devScore: candidate.devScore,
    devSpread,
    brotliBytes,
    macsPerToken: modelPlan.macsPerToken,
    trainSeconds: result.seconds,
    gate: pass ? 'pass' : 'fail',
  })
  ctx.print(`try: appended to tries.jsonl (gate ${pass ? 'pass' : 'fail'})`)
  return pass ? 0 : 1
}
