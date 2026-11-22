// `gpu-engine promote`: the only command that reads the test set, and `promote --verify`, the CI gate that reads none.
// Owner: H4 (`--seal`: H5). SPEC.md section 6 (Promote, Report, Verify) and sections 7 and 8.

import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { basename, dirname, extname, join } from 'node:path'
import { promisify } from 'node:util'
import { diagnostic, engineError, formatDiagnostic, GpuEngineError } from '../errors.ts'
import { plan as planOf } from '../kit/plan.ts'
import { decode, dequantize } from '../kit/weights.ts'
import type {
  CommandContext,
  Diagnostic,
  Example,
  GateFile,
  ModelDefinition,
  ModelPlan,
  ParityFile,
  Project,
  PromotedEntry,
  Report,
  ScoreTable,
  SealLevel,
} from '../types.ts'
import {
  checkData,
  goldProblem,
  LOCK_FILE,
  LOCK_KINDS,
  parseLock,
  runDataStep,
  SET_KINDS,
  setPattern,
} from './dataset.ts'
import type { DataLock, LockKind } from './dataset.ts'
import { evaluate } from './evaluate.ts'
import { brotliSize, formatGateLine, GATE_FILE, gateLines, gatePasses, gateText, readGateFile } from './gate.ts'
import { listSetFiles, readDataFile, readExamples } from './io.ts'
import { formatTable, lockHashes, readCandidate, staleReason } from './loop.ts'
import { loadProject } from './project.ts'
import {
  MODEL_CARD_FILE,
  PARITY_FILE,
  parseParity,
  parseReport,
  renderModelCard,
  renderResults,
  renderWeightsModule,
  REPORT_FILE,
  reportText,
  RESULTS_FILE,
  WEIGHTS_MODULE_FILE,
  weightsPath,
} from './report.ts'
import { muteOutput } from './mute.ts'
import type { OutputMute } from './mute.ts'
import { isSealed, levelAgrees, lockBeforeSeal, sealKey, sealTestSet } from './seal.ts'
import { inputText, listTestFiles, normalize, readSealed, scanTestReferences } from './sealed.ts'

const READS_FILE = 'reads.jsonl'

/** Test inputs shorter than this after normalising are not scanned: they look like ordinary words and numbers. */
export const SCAN_MIN_LENGTH = 8

const run = promisify(execFile)

async function headCommit(dir: string): Promise<string> {
  try {
    const { stdout } = await run('git', ['rev-parse', 'HEAD'], { cwd: dir })
    return stdout.trim()
  } catch {
    return 'none'
  }
}

function sha256(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

async function readOptional(path: string): Promise<string | undefined> {
  try {
    return await readFile(path, 'utf8')
  } catch (error) {
    if (isMissingFile(error)) return undefined
    throw error
  }
}

/** The number of `examples` rows (counted test reads) in `reads.jsonl`. */
export async function countTestReads(project: Pick<Project, 'dir'>): Promise<number> {
  const text = (await readOptional(join(project.dir, READS_FILE))) ?? ''
  let reads = 0
  for (const line of text.split('\n')) {
    if (line.trim() === '') continue
    try {
      const row: unknown = JSON.parse(line)
      if (typeof row === 'object' && row !== null && 'kind' in row && row.kind === 'examples') reads++
    } catch {
      // A line that does not parse is not a counted read.
    }
  }
  return reads
}

/**
 * The scan every outgoing string of `promote` goes through: returns how many distinct test inputs appear in `texts`,
 * comparing lowercased text with whitespace collapsed. Inputs shorter than `SCAN_MIN_LENGTH` are not scanned.
 */
export function testInputScanner(
  sets: Readonly<Record<string, readonly Example[]>>,
): (texts: readonly string[]) => number {
  const inputs = new Set<string>()
  for (const examples of Object.values(sets)) {
    for (const example of examples) {
      const text = normalize(inputText(example.input))
      if (text.length >= SCAN_MIN_LENGTH) inputs.add(text)
    }
  }
  return (texts) => {
    const haystacks = texts.map(normalize)
    let found = 0
    for (const input of inputs) if (haystacks.some((haystack) => haystack.includes(input))) found++
    return found
  }
}

function leaked(found: number, where: string): GpuEngineError {
  const inputs = `${found} test ${found === 1 ? 'input' : 'inputs'}`
  return engineError('DATA_TEST_PRINTED', `${inputs} appeared in ${where}; nothing was printed or written`)
}

/** An error raised after the read, as it may leave `promote`: its text scanned, a hit replaced by its count. */
function screened(error: unknown, scan: (texts: readonly string[]) => number): unknown {
  const texts = [String(error)]
  if (error instanceof GpuEngineError) texts.push(formatDiagnostic(error.diagnostic))
  if (typeof error === 'object' && error !== null && 'message' in error) texts.push(String(error.message))
  const found = scan(texts)
  return found === 0 ? error : leaked(found, 'an error message')
}

const rows = (total: number) => `${total} ${total === 1 ? 'row' : 'rows'}`

/**
 * `DATA_ROW_INVALID` and `DATA_LABEL_UNKNOWN` for test rows whose gold does not fit the head, by the rules the data step
 * applies to train and dev (a retrieve head's gold ids against the table): set and count only.
 */
function checkTestRows(project: Project, sets: Readonly<Record<string, readonly Example[]>>): Diagnostic[] {
  const ids = project.table === undefined ? undefined : new Set(project.table.map((row) => row.id))
  const outside =
    project.model.head.kind === 'retrieve'
      ? 'a gold id that names no row of the table'
      : 'a gold label outside the head'
  const found: Diagnostic[] = []
  for (const [set, examples] of Object.entries(sets)) {
    const problems = examples.map((example) => goldProblem(project.model, example, ids))
    const invalid = problems.filter((problem) => problem === 'invalid').length
    const unknown = problems.filter((problem) => problem === 'unknown').length
    if (invalid > 0) {
      found.push(
        diagnostic('DATA_ROW_INVALID', `test set ${set}: ${rows(invalid)} with gold not in the shape of the head`),
      )
    }
    if (unknown > 0) found.push(diagnostic('DATA_LABEL_UNKNOWN', `test set ${set}: ${rows(unknown)} with ${outside}`))
  }
  return found
}

const times = (count: number) => `${count} ${count === 1 ? 'time' : 'times'}`

/**
 * Scores the test sets under the output mute, letting deferred output run after each set. A throw from the user's
 * metric, decode or baselines keeps only the set and its row count; any attempt to print is `DATA_TEST_PRINTED` with
 * the set and the count of attempts.
 */
async function scoreTestSets(
  project: Project,
  weights: Float32Array,
  sets: Readonly<Record<string, readonly Example[]>>,
  mute: OutputMute,
): Promise<ScoreTable> {
  const table: Record<string, ScoreTable[string]> = {}
  for (const [set, examples] of Object.entries(sets)) {
    const before = mute.attempts()
    let result: ScoreTable | undefined
    try {
      result = evaluate(project, weights, { [set]: examples })
    } catch {
      result = undefined
    }
    await mute.settle()
    const attempts = mute.attempts() - before
    if (attempts > 0) {
      throw engineError(
        'DATA_TEST_PRINTED',
        `metric, decode or a baseline tried to print ${times(attempts)} while test set ${set} was scored; nothing was printed`,
      )
    }
    if (result === undefined) {
      // The original error can quote a test example, so only the set and its size leave this function.
      throw engineError(
        'PROMOTE_SCORE_FAILED',
        `metric, decode or a baseline threw while scoring test set ${set} (${examples.length} rows)`,
      )
    }
    Object.assign(table, result)
  }
  return table
}

function modelColumn(table: ScoreTable): Record<string, number> {
  return Object.fromEntries(Object.entries(table).map(([set, scores]) => [set, scores.model]))
}

function spread(devBySeed: Readonly<Record<string, number>>): number {
  const scores = Object.values(devBySeed)
  return scores.length === 0 ? 0 : Math.max(...scores) - Math.min(...scores)
}

/** `parity.json` when it was measured on these weights, else `null`. */
async function readParity(project: Pick<Project, 'dir'>, weights: string): Promise<ParityFile | null> {
  const text = await readOptional(join(project.dir, PARITY_FILE))
  const parity = text === undefined ? null : parseParity(text)
  return parity !== null && parity.weights === weights ? parity : null
}

function lockData(lock: DataLock): Report['data'] {
  const entry = (kind: LockKind) =>
    Object.fromEntries(
      Object.entries(lock[kind]?.files ?? {}).map(([file, { sha256: hash, examples }]) => [
        file,
        { sha256: hash, examples },
      ]),
    )
  const sets = { train: entry('train'), dev: entry('dev'), test: entry('test') }
  return lock.table === undefined ? sets : { ...sets, table: entry('table') }
}

function printDiagnostics(ctx: CommandContext, found: readonly Diagnostic[]): boolean {
  for (const entry of found) ctx.printError(formatDiagnostic(entry))
  return found.length > 0
}

async function writeText(project: Project, path: string, content: string | Uint8Array): Promise<void> {
  const target = join(project.dir, path)
  await mkdir(dirname(target), { recursive: true })
  await writeFile(target, content)
}

async function promote(ctx: CommandContext, project: Project, mute: OutputMute): Promise<number> {
  // Level 3: CI and the key before anything else (SPEC.md section 7, Level 3).
  const key = (await isSealed(project, (await readGateFile(project)).level)) ? sealKey(process.env) : undefined
  const modelPlan = planOf(project.model)
  if (printDiagnostics(ctx, await scanTestReferences(project.dir))) return 1
  const { candidate, bytes } = await readCandidate(project)
  const step = await runDataStep(ctx, project)
  if (printDiagnostics(ctx, step.diagnostics)) return 1
  const stale = staleReason(candidate, modelPlan.hash, lockHashes(step.lock))
  if (stale !== undefined) throw engineError('PROMOTE_CANDIDATE_STALE', stale)
  const weights = dequantize(decode(bytes), modelPlan)
  const dev = evaluate(project, weights, step.examples.dev)
  const gate = await readGateFile(project)
  // A promotion read from sealed files is a level 3 promotion, whatever gate.json said (SPEC.md section 7, Level 3).
  const level = (await listTestFiles(project, setPattern(project, 'test'))).sealed.length > 0 ? 3 : gate.level

  // The one counted read. From here the package's output is muted, and every printed line, written file and error
  // message is scanned first.
  mute.start()
  const testSets = await readSealed(ctx, project, key)
  const scan = testInputScanner(testSets)
  try {
    const rowFindings = checkTestRows(project, testSets)
    const inRows = scan(rowFindings.map(formatDiagnostic))
    if (inRows > 0) throw leaked(inRows, 'what promote was about to print or write')
    if (printDiagnostics(ctx, rowFindings)) return 1
    const test = await scoreTestSets(project, weights, testSets, mute)
    const brotliBytes = brotliSize(bytes)
    const data = lockData(step.lock)
    const lines = gateLines({
      noise: project.evaluation.gate.noise,
      budgets: project.model.budgets,
      promoted: gate.promoted,
      scores: { dev, test },
      spread: candidate.devSpread,
      brotliBytes,
      macsPerToken: modelPlan.macsPerToken,
      data: { files: SET_KINDS.reduce((total, kind) => total + Object.keys(data[kind]).length, 0), changed: [] },
    })
    const pass = gatePasses(lines)
    const report = buildReport({
      project,
      modelPlan,
      bytes,
      brotliBytes,
      candidate,
      data,
      dev,
      test,
      lines,
      level,
      commit: await headCommit(project.dir),
      testReads: await countTestReads(project),
    })
    const parity = await readParity(project, report.weights.sha256)
    const baselines = Object.keys(project.evaluation.baselines)
    const printed = [
      ...formatTable('dev', dev, baselines),
      '',
      ...formatTable('test', test, baselines),
      '',
      ...lines.map(formatGateLine),
      '',
      pass
        ? `promoted: ${weightsPath(report.name)} (${bytes.byteLength} bytes, ${brotliBytes} Brotli bytes); test reads ${report.testReads}`
        : 'not promoted: a gate line failed; nothing was written',
    ]
    const files: [string, string][] = pass ? outputs(report, bytes, level, parity, project.model) : []
    const found = scan([...printed, ...files.map(([, content]) => content)])
    if (found > 0) throw leaked(found, 'what promote was about to print or write')
    await mute.settle()
    if (mute.attempts() > 0) {
      throw engineError(
        'DATA_TEST_PRINTED',
        `metric, decode or a baseline tried to print ${times(mute.attempts())} after the test sets were scored; nothing was printed or written`,
      )
    }
    if (pass) {
      await writeText(project, weightsPath(report.name), bytes)
      for (const [path, content] of files) await writeText(project, path, content)
    }
    for (const line of printed) ctx.print(line)
    return pass ? 0 : 1
  } catch (error) {
    throw screened(error, scan)
  }
}

interface ReportInput {
  readonly project: Project
  readonly modelPlan: ModelPlan
  readonly bytes: Uint8Array
  readonly brotliBytes: number
  readonly candidate: Awaited<ReturnType<typeof readCandidate>>['candidate']
  readonly data: Report['data']
  readonly dev: ScoreTable
  readonly test: ScoreTable
  readonly lines: Report['gate']
  readonly level: SealLevel
  readonly commit: string
  readonly testReads: number
}

function buildReport(input: ReportInput): Report {
  const { candidate, modelPlan } = input
  return {
    name: input.project.model.name,
    date: new Date().toISOString(),
    commit: input.commit,
    definition: modelPlan.hash,
    weights: { sha256: sha256(input.bytes), bytes: input.bytes.byteLength, brotliBytes: input.brotliBytes },
    params: modelPlan.size,
    macsPerToken: modelPlan.macsPerToken,
    train: {
      seeds: candidate.seeds,
      chosenSeed: candidate.seed,
      checkpoint: candidate.checkpoint,
      steps: candidate.steps,
      seconds: candidate.trainSeconds,
      devBySeed: candidate.devBySeed,
    },
    data: input.data,
    dev: input.dev,
    test: input.test,
    gate: input.lines,
    testReads: input.testReads,
    level: input.level,
  }
}

/** The promoted entry `gate.json` holds for a report. */
function promotedEntry(report: Report): PromotedEntry {
  return {
    at: report.date,
    commit: report.commit,
    weights: report.weights.sha256,
    definition: report.definition,
    dev: modelColumn(report.dev),
    test: modelColumn(report.test),
  }
}

/** Every text file a promotion writes, with its path. The weights file itself is written beside them. */
function outputs(
  report: Report,
  bytes: Uint8Array,
  level: GateFile['level'],
  parity: ParityFile | null,
  definition: ModelDefinition,
): [string, string][] {
  return [
    [WEIGHTS_MODULE_FILE, renderWeightsModule(report.name, report.weights.sha256, bytes)],
    [GATE_FILE, gateText({ level, promoted: promotedEntry(report) })],
    [REPORT_FILE, reportText(report)],
    [MODEL_CARD_FILE, renderModelCard(report, parity, definition)],
    [RESULTS_FILE, renderResults(report)],
  ]
}

// `promote --verify`: the CI gate. Reads no test data; the data checks take a digest like every other command.

async function readReport(project: Pick<Project, 'dir'>): Promise<Report> {
  const text = await readOptional(join(project.dir, REPORT_FILE))
  if (text === undefined) {
    throw engineError('VERIFY_REPORT_INVALID', `${REPORT_FILE} does not exist; nothing was promoted`, {
      file: REPORT_FILE,
    })
  }
  return parseReport(text)
}

/** The dev examples per named set, decoded through io.ts the way the data step decodes them. */
async function readDevSets(project: Project): Promise<Record<string, Example[]>> {
  const sets: Record<string, Example[]> = {}
  for (const file of await listSetFiles(project, setPattern(project, 'dev'))) {
    sets[basename(file, extname(file))] = await readExamples(project, file)
  }
  return sets
}

/**
 * Files whose hash in `data.lock.json` is not the one `report.json` recorded, with what differs. A report written
 * before the seal is compared with each sealed file's plaintext hash (SPEC.md section 7, Level 3). The table is
 * compared when the report records one; a report written before the table was recorded has none to compare.
 */
export function dataAgainstReport(report: Report, sealedLock: DataLock): Diagnostic[] {
  const lock = report.level === 3 ? sealedLock : lockBeforeSeal(sealedLock)
  const found: Diagnostic[] = []
  for (const kind of LOCK_KINDS) {
    const recorded = report.data[kind]
    if (recorded === undefined) continue
    const locked = lock[kind]?.files ?? {}
    for (const file of [...new Set([...Object.keys(recorded), ...Object.keys(locked)])].toSorted()) {
      const before = recorded[file]?.sha256
      const now = locked[file]?.sha256
      if (before !== undefined && before === now) continue
      let message: string
      if (before === undefined) message = `${file} is in ${LOCK_FILE} but not in ${REPORT_FILE}`
      else if (now === undefined) message = `${file} is in ${REPORT_FILE} but not in ${LOCK_FILE}`
      else message = `${file} has another SHA-256 in ${LOCK_FILE} than the one ${REPORT_FILE} recorded`
      found.push(diagnostic('DATA_HASH_CHANGED', message, { file }))
    }
  }
  return found
}

async function readLockFile(project: Project): Promise<DataLock> {
  try {
    return parseLock(await readDataFile(project, LOCK_FILE)) ?? {}
  } catch (error) {
    if (isMissingFile(error)) return {}
    throw error
  }
}

/** The first field where the re-scored dev table differs from the report's, or `undefined`. */
function tableDifference(rescored: ScoreTable, recorded: ScoreTable): string | undefined {
  const sets = [...new Set([...Object.keys(rescored), ...Object.keys(recorded)])]
  for (const set of sets) {
    const now = rescored[set]
    const then = recorded[set]
    if (now === undefined) return `dev ${set} is in ${REPORT_FILE} but has no examples now`
    if (then === undefined) return `dev ${set} has no row in ${REPORT_FILE}`
    if (now.examples !== then.examples) return `dev ${set}: ${now.examples} examples now, ${then.examples} recorded`
    const pairs: [string, number, number | undefined][] = [
      ['model', now.model, then.model],
      ['oracle', now.oracle, then.oracle],
      ...Object.entries(now.baselines).map(([name, value]): [string, number, number | undefined] => [
        `baseline ${name}`,
        value,
        then.baselines[name],
      ]),
    ]
    if (Object.keys(then.baselines).length !== Object.keys(now.baselines).length) {
      return `dev ${set}: the baselines are not the ones ${REPORT_FILE} recorded`
    }
    for (const [method, value, before] of pairs) {
      if (before !== value) {
        return `dev ${set} ${method}: re-scored ${value}, ${REPORT_FILE} says ${String(before)}`
      }
    }
  }
  return undefined
}

function sameScores(a: Readonly<Record<string, number>>, b: Readonly<Record<string, number>>): boolean {
  const left = Object.entries(a)
  const right = new Map(Object.entries(b))
  return left.length === right.size && left.every(([key, value]) => right.get(key) === value)
}

/** The first field where `gate.json` disagrees with the report, or `undefined`. */
function gateDifference(gate: GateFile, report: Report): string | undefined {
  if (!levelAgrees(gate.level, report.level)) return `level ${gate.level}, ${REPORT_FILE} says ${report.level}`
  if (gate.promoted === null) return 'promoted is null'
  const expected = promotedEntry(report)
  for (const key of ['at', 'commit', 'weights', 'definition'] as const) {
    if (gate.promoted[key] !== expected[key]) return `promoted.${key} is not the one ${REPORT_FILE} records`
  }
  for (const key of ['dev', 'test'] as const) {
    if (!sameScores(gate.promoted[key], expected[key]))
      return `promoted.${key} is not the model score per set in ${REPORT_FILE}`
  }
  return undefined
}

interface Verified {
  readonly failures: Diagnostic[]
  readonly passes: string[]
}

async function verifyWeights(
  project: Project,
  modelPlan: ModelPlan,
  report: Report,
  result: Verified,
): Promise<Uint8Array | undefined> {
  const path = weightsPath(report.name)
  let bytes: Uint8Array
  try {
    bytes = await readFile(join(project.dir, path))
  } catch (error) {
    if (!isMissingFile(error)) throw error
    result.failures.push(diagnostic('VERIFY_WEIGHTS_CHANGED', `${path} does not exist`, { file: path }))
    return undefined
  }
  if (modelPlan.hash !== report.definition) {
    const message = `the model file hashes to ${modelPlan.hash}; ${REPORT_FILE} was promoted from ${report.definition}`
    result.failures.push(diagnostic('WEIGHTS_DEFINITION_MISMATCH', message, { file: REPORT_FILE }))
    return undefined
  }
  const hash = sha256(bytes)
  const brotliBytes = brotliSize(bytes)
  const { weights } = report
  if (hash !== weights.sha256 || bytes.byteLength !== weights.bytes || brotliBytes !== weights.brotliBytes) {
    const message = `${path} has SHA-256 ${hash}, ${bytes.byteLength} bytes and ${brotliBytes} Brotli bytes; ${REPORT_FILE} records ${weights.sha256}, ${weights.bytes} and ${weights.brotliBytes}`
    result.failures.push(diagnostic('VERIFY_WEIGHTS_CHANGED', message, { file: path }))
    return undefined
  }
  result.passes.push(`weights: ${path} matches ${REPORT_FILE} (SHA-256 ${hash})`)
  return bytes
}

async function verify(ctx: CommandContext, project: Project): Promise<number> {
  const modelPlan = planOf(project.model)
  const result: Verified = { failures: [], passes: [] }
  const { failures, passes } = result
  const scanned = await scanTestReferences(project.dir)
  failures.push(...scanned)
  if (scanned.length === 0) passes.push('level 1 scan: no code names the test folder')

  const report = await readReport(project)
  const dataFindings = [...(await checkData(ctx, project)), ...dataAgainstReport(report, await readLockFile(project))]
  failures.push(...dataFindings)
  if (dataFindings.length === 0) {
    const files = SET_KINDS.reduce((total, kind) => total + Object.keys(report.data[kind]).length, 0)
    passes.push(`data: ${files} files pass the data checks and match ${LOCK_FILE} and ${REPORT_FILE}`)
  }

  const bytes = await verifyWeights(project, modelPlan, report, result)
  let dev = report.dev
  if (bytes !== undefined && dataFindings.length === 0) {
    dev = evaluate(project, dequantize(decode(bytes), modelPlan), await readDevSets(project))
    const difference = tableDifference(dev, report.dev)
    if (difference === undefined) passes.push(`dev: re-scored, equal to ${REPORT_FILE}`)
    else failures.push(diagnostic('VERIFY_SCORE_CHANGED', difference, { file: REPORT_FILE }))
  }

  let gate: GateFile | undefined
  try {
    gate = await readGateFile(project)
  } catch (error) {
    if (!(error instanceof GpuEngineError)) throw error
    failures.push(error.diagnostic)
  }
  if (gate !== undefined) {
    const difference = gateDifference(gate, report)
    if (difference === undefined) passes.push(`${GATE_FILE}: level and promoted entry match ${REPORT_FILE}`)
    else failures.push(diagnostic('VERIFY_SCORE_CHANGED', `${GATE_FILE}: ${difference}`, { file: GATE_FILE }))
    const lines = gateLines({
      noise: project.evaluation.gate.noise,
      budgets: project.model.budgets,
      promoted: gate.promoted,
      scores: { dev },
      spread: spread(report.train.devBySeed),
      brotliBytes: bytes === undefined ? report.weights.brotliBytes : brotliSize(bytes),
      macsPerToken: modelPlan.macsPerToken,
      data: { files: 0, changed: [] },
    }).filter((line) => line.name !== 'data')
    for (const line of lines) {
      if (line.pass || line.code === undefined) passes.push(`${line.name}: ${line.detail}`)
      else failures.push(diagnostic(line.code, `${line.name}: ${line.detail}`))
    }
  }

  const reads = await countTestReads(project)
  if (reads >= report.testReads)
    passes.push(`${READS_FILE}: ${reads} test reads, ${REPORT_FILE} counts ${report.testReads}`)
  else {
    const message = `${READS_FILE} has ${reads} test reads; ${REPORT_FILE} counts ${report.testReads}`
    failures.push(diagnostic('VERIFY_READS_MISSING', message, { file: READS_FILE }))
  }

  const expected: [string, string][] = [
    [MODEL_CARD_FILE, renderModelCard(report, await readParity(project, report.weights.sha256), project.model)],
    [RESULTS_FILE, renderResults(report)],
  ]
  if (bytes !== undefined) {
    expected.push([WEIGHTS_MODULE_FILE, renderWeightsModule(report.name, report.weights.sha256, bytes)])
  }
  const stale: string[] = []
  for (const [path, content] of expected) {
    if ((await readOptional(join(project.dir, path))) === content) continue
    stale.push(path)
    failures.push(diagnostic('VERIFY_FILE_STALE', `${path} is not what ${REPORT_FILE} regenerates`, { file: path }))
  }
  if (stale.length === 0)
    passes.push(`generated files: ${expected.map(([path]) => path).join(', ')} regenerate byte-identical`)

  for (const line of passes) ctx.print(`pass  ${line}`)
  printDiagnostics(ctx, failures)
  ctx.print(
    failures.length === 0
      ? 'verify: pass'
      : `verify: ${failures.length} ${failures.length === 1 ? 'failure' : 'failures'}`,
  )
  return failures.length === 0 ? 0 : 1
}

/**
 * Promotes the candidate under the output mute (SPEC.md section 6, Output mute), installed before the package's code
 * loads. With `--verify` checks the committed promotion without reading test data; with `--seal` seals the test set.
 */
export async function runPromote(ctx: CommandContext): Promise<number> {
  if (ctx.flags.seal === true) return sealTestSet(ctx, await loadProject(ctx.dir))
  if (ctx.flags.verify === true) return verify(ctx, await loadProject(ctx.dir))
  const mute = muteOutput()
  const printing: CommandContext = {
    ...ctx,
    print: (line) => mute.own(() => ctx.print(line)),
    printError: (line) => mute.own(() => ctx.printError(line)),
  }
  let code: number
  try {
    code = await promote(printing, await loadProject(ctx.dir), mute)
    await mute.settle()
    if (code === 0 && mute.attempts() > 0) {
      const message = `the package code tried to print ${times(mute.attempts())} after the promotion was written; nothing was printed`
      printing.printError(formatDiagnostic(diagnostic('DATA_TEST_PRINTED', message)))
      code = 1
    }
  } catch (error) {
    await mute.settle()
    if (ctx.ownsProcess !== true) {
      mute.restore()
      throw error
    }
    // The process keeps the mute until it exits, so the error is printed here, past it, and not by the CLI.
    if (error instanceof GpuEngineError) printing.printError(formatDiagnostic(error.diagnostic))
    else printing.printError(error instanceof Error ? error.message : String(error))
    code = 1
  }
  if (ctx.ownsProcess !== true) {
    mute.restore()
    return code
  }
  let reported = false
  mute.hold(() => {
    process.exitCode = 1
    if (reported) return
    reported = true
    const message = 'the package code tried to print after promote returned; nothing was printed'
    printing.printError(formatDiagnostic(diagnostic('DATA_TEST_PRINTED', message)))
  })
  return code
}
