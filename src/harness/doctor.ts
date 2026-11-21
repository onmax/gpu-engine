// `gpu-engine doctor`: every check that needs no training and no test read, each finding with why and fix.
// Owner: H6. SPEC.md section 6 (Doctor). Writes no data and no lock, runs no generator, and calls no function the
// package supplies; the test set is only digested by the data checks.

import { createHash } from 'node:crypto'
import { readFile, stat } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { diagnostic, formatDiagnostic, GpuEngineError } from '../errors.ts'
import { plan as planOf } from '../kit/plan.ts'
import type { CommandContext, Diagnostic, GateFile, Project, Report, SetKind } from '../types.ts'
import { checkData, LOCK_FILE, parseLock, SET_KINDS, setPattern } from './dataset.ts'
import type { DataLock } from './dataset.ts'
import { brotliSize, GATE_FILE, readGateFile } from './gate.ts'
import { listSetFiles, readDataFile } from './io.ts'
import { loadProject } from './project.ts'
import { countTestReads } from './promote.ts'
import {
  MODEL_CARD_FILE,
  PARITY_FILE,
  parseParity,
  parseReport,
  renderModelCard,
  renderResults,
  renderWeightsModule,
  REPORT_FILE,
  RESULTS_FILE,
  WEIGHTS_MODULE_FILE,
  weightsPath,
} from './report.ts'
import { checkSeal, levelAgrees, lockBeforeSeal } from './seal.ts'
import { scanTestReferences } from './sealed.ts'
import { checkShip } from './ship.ts'

const READS_FILE = 'reads.jsonl'

/** What doctor found: findings fail it; `pass` and `note` lines say what was checked or skipped. */
export interface DoctorResult {
  readonly findings: Diagnostic[]
  readonly lines: string[]
}

function sha256(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

async function readOptional(path: string): Promise<Uint8Array | undefined> {
  try {
    return await readFile(path)
  } catch (error) {
    if (isMissingFile(error)) return undefined
    throw error
  }
}

async function readOptionalText(path: string): Promise<string | undefined> {
  const bytes = await readOptional(path)
  return bytes === undefined ? undefined : new TextDecoder().decode(bytes)
}

async function isFolder(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory()
  } catch (error) {
    if (isMissingFile(error)) return false
    throw error
  }
}

/** An `Error` from any realm, where `instanceof Error` is false. */
function isError(value: unknown): value is Error {
  return Object.prototype.toString.call(value) === '[object Error]'
}

/** A hook that a later version of gpu-engine fills in. It throws `not implemented: <unit>` until then. */
function isUnbuilt(error: unknown): boolean {
  return isError(error) && !(error instanceof GpuEngineError) && error.message.startsWith('not implemented:')
}

const plural = (count: number, noun: string) => `${count} ${count === 1 ? noun : `${noun}s`}`

/** Sets whose folder holds no file at all while `defineDataset` declares generators: `loop` will write them. */
async function setsToGenerate(project: Project): Promise<SetKind[]> {
  if (project.evaluation.data.generate === undefined) return []
  const pending: SetKind[] = []
  for (const kind of SET_KINDS) {
    const folder = dirname(setPattern(project, kind))
    if ((await listSetFiles(project, `${folder}/*`)).length === 0) pending.push(kind)
  }
  return pending
}

/** The `DATA_SET_MISSING` finding the data checks report for `kind`. */
function missingSet(entry: Diagnostic, kind: SetKind): boolean {
  return entry.code === 'DATA_SET_MISSING' && entry.message.endsWith(`so the ${kind} set is missing`)
}

/** `data.lock.json` as written, or an empty lock when it is missing or not a lock (the data checks report that). */
async function readLock(project: Project): Promise<DataLock> {
  try {
    return parseLock(await readDataFile(project, LOCK_FILE)) ?? {}
  } catch (error) {
    if (isMissingFile(error)) return {}
    throw error
  }
}

async function checkDataStep(ctx: CommandContext, project: Project, result: DoctorResult): Promise<DataLock> {
  const pending = await setsToGenerate(project)
  const found = (await checkData(ctx, project)).filter((entry) => !pending.some((kind) => missingSet(entry, kind)))
  result.findings.push(...found)
  if (pending.length > 0) {
    result.lines.push(
      `note  data: ${pending.join(', ')} ${pending.length === 1 ? 'has' : 'have'} no files yet; \`gpu-engine loop\` will generate ${pending.length === 1 ? 'it' : 'them'} with defineDataset.generate (doctor writes no data)`,
    )
  }
  const lock = await readLock(project)
  const unrecorded = SET_KINDS.filter((kind) => lock[kind] === undefined && !pending.includes(kind))
  if (unrecorded.length > 0) {
    result.lines.push(
      `note  ${LOCK_FILE}: no entry for ${unrecorded.join(', ')} yet; \`gpu-engine loop\` records it once every data check passes (doctor writes no lock)`,
    )
  }
  if (found.length === 0) result.lines.push('pass  data: the section 7 data checks found nothing')
  return lock
}

async function checkGate(project: Project, result: DoctorResult): Promise<GateFile | undefined> {
  try {
    const gate = await readGateFile(project)
    const state = `level ${gate.level}, ${gate.promoted === null ? 'nothing promoted' : 'promoted'}`
    if ((await readOptional(join(project.dir, GATE_FILE))) === undefined) {
      result.lines.push(`note  ${GATE_FILE}: no file yet, so ${state}`)
    } else result.lines.push(`pass  ${GATE_FILE}: ${state}`)
    return gate
  } catch (error) {
    if (!(error instanceof GpuEngineError)) throw error
    result.findings.push(error.diagnostic)
    return undefined
  }
}

async function checkWeightsBudget(project: Project, result: DoctorResult): Promise<Uint8Array | undefined> {
  const path = weightsPath(project.model.name)
  const bytes = await readOptional(join(project.dir, path))
  if (bytes === undefined) return undefined
  const brotliBytes = brotliSize(bytes)
  const budget = project.model.budgets.brotliBytes
  const detail = `${path} is ${brotliBytes} Brotli bytes; budgets.brotliBytes is ${budget}`
  if (brotliBytes > budget) result.findings.push(diagnostic('BUDGET_BYTES_EXCEEDED', detail, { file: path }))
  else result.lines.push(`pass  budget: ${detail}`)
  return bytes
}

/** Files whose hash in `data.lock.json` is not the one `report.json` recorded, before the seal when it predates it. */
function lockAgainstReport(report: Report, sealedLock: DataLock): Diagnostic[] {
  const lock = report.level === 3 ? sealedLock : lockBeforeSeal(sealedLock)
  const found: Diagnostic[] = []
  for (const kind of SET_KINDS) {
    const recorded = report.data[kind]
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

function sameScores(a: Readonly<Record<string, number>>, b: Readonly<Record<string, number>>): boolean {
  const left = Object.entries(a)
  const right = new Map(Object.entries(b))
  return left.length === right.size && left.every(([key, value]) => right.get(key) === value)
}

function modelColumn(table: Report['dev']): Record<string, number> {
  return Object.fromEntries(Object.entries(table).map(([set, scores]) => [set, scores.model]))
}

/** The first field where `gate.json` disagrees with the report, or `undefined`. */
function gateDifference(gate: GateFile, report: Report): string | undefined {
  if (!levelAgrees(gate.level, report.level)) return `level ${gate.level}, ${REPORT_FILE} says ${report.level}`
  const { promoted } = gate
  if (promoted === null) return `promoted is null, ${REPORT_FILE} records a promotion`
  const expected = { at: report.date, commit: report.commit, weights: report.weights.sha256 }
  for (const key of ['at', 'commit', 'weights'] as const) {
    if (promoted[key] !== expected[key]) return `promoted.${key} is not the one ${REPORT_FILE} records`
  }
  if (promoted.definition !== report.definition) return `promoted.definition is not the one ${REPORT_FILE} records`
  if (!sameScores(promoted.dev, modelColumn(report.dev))) return `promoted.dev is not the model score per set`
  if (!sameScores(promoted.test, modelColumn(report.test))) return `promoted.test is not the model score per set`
  return undefined
}

interface ReportInputs {
  readonly lock: DataLock
  readonly gate: GateFile | undefined
  readonly weights: Uint8Array | undefined
}

async function checkReport(project: Project, inputs: ReportInputs, result: DoctorResult): Promise<void> {
  const { findings, lines } = result
  const text = await readOptionalText(join(project.dir, REPORT_FILE))
  if (text === undefined) {
    if (inputs.gate?.promoted === undefined || inputs.gate.promoted === null) {
      lines.push(`note  ${REPORT_FILE}: nothing promoted yet, so there is no report to check`)
      return
    }
    const message = `${GATE_FILE} records a promotion, but ${REPORT_FILE} does not exist`
    findings.push(diagnostic('VERIFY_REPORT_INVALID', message, { file: REPORT_FILE }))
    return
  }
  let report: Report
  try {
    report = parseReport(text)
  } catch (error) {
    if (!(error instanceof GpuEngineError)) throw error
    findings.push(error.diagnostic)
    return
  }
  const before = findings.length

  const definition = planOf(project.model).hash
  if (definition !== report.definition) {
    const message = `the model file hashes to ${definition}; ${REPORT_FILE} was promoted from ${report.definition}`
    findings.push(diagnostic('WEIGHTS_DEFINITION_MISMATCH', message, { file: REPORT_FILE }))
  }

  const path = weightsPath(report.name)
  const bytes = report.name === project.model.name ? inputs.weights : await readOptional(join(project.dir, path))
  if (bytes === undefined) {
    findings.push(diagnostic('VERIFY_WEIGHTS_CHANGED', `${path} does not exist`, { file: path }))
  } else {
    const hash = sha256(bytes)
    const brotliBytes = brotliSize(bytes)
    const { weights } = report
    if (hash !== weights.sha256 || bytes.byteLength !== weights.bytes || brotliBytes !== weights.brotliBytes) {
      const message = `${path} has SHA-256 ${hash}, ${bytes.byteLength} bytes and ${brotliBytes} Brotli bytes; ${REPORT_FILE} records ${weights.sha256}, ${weights.bytes} and ${weights.brotliBytes}`
      findings.push(diagnostic('VERIFY_WEIGHTS_CHANGED', message, { file: path }))
    }
  }

  findings.push(...lockAgainstReport(report, inputs.lock))

  if (inputs.gate !== undefined) {
    const difference = gateDifference(inputs.gate, report)
    if (difference !== undefined) {
      findings.push(diagnostic('VERIFY_SCORE_CHANGED', `${GATE_FILE}: ${difference}`, { file: GATE_FILE }))
    }
  }

  const reads = await countTestReads(project)
  if (reads < report.testReads) {
    const message = `${READS_FILE} has ${plural(reads, 'test read')}; ${REPORT_FILE} counts ${report.testReads}`
    findings.push(diagnostic('VERIFY_READS_MISSING', message, { file: READS_FILE }))
  }

  const parityText = await readOptionalText(join(project.dir, PARITY_FILE))
  const parsed = parityText === undefined ? null : parseParity(parityText)
  const parity = parsed !== null && parsed.weights === report.weights.sha256 ? parsed : null
  const expected: [string, string][] = [
    [MODEL_CARD_FILE, renderModelCard(report, parity)],
    [RESULTS_FILE, renderResults(report)],
  ]
  if (bytes !== undefined) {
    expected.push([WEIGHTS_MODULE_FILE, renderWeightsModule(report.name, report.weights.sha256, bytes)])
  }
  for (const [file, content] of expected) {
    if ((await readOptionalText(join(project.dir, file))) === content) continue
    findings.push(diagnostic('VERIFY_FILE_STALE', `${file} is not what ${REPORT_FILE} regenerates`, { file }))
  }

  if (findings.length === before) {
    lines.push(
      `pass  ${REPORT_FILE}: agrees with the model file, ${path}, ${LOCK_FILE}, ${GATE_FILE}, ${READS_FILE} and ${expected.map(([file]) => file).join(', ')}`,
    )
  }
}

/** Runs a check a later version fills in; until then a note says it was skipped. */
async function hook(name: string, check: () => Promise<Diagnostic[]>, result: DoctorResult): Promise<void> {
  let found: Diagnostic[]
  try {
    found = await check()
  } catch (error) {
    if (!isUnbuilt(error)) throw error
    result.lines.push(`note  ${name}: skipped, this version of gpu-engine does not run them yet`)
    return
  }
  result.findings.push(...found)
  if (found.length === 0) result.lines.push(`pass  ${name}: nothing found`)
}

/** Every doctor check on the package in `ctx.dir`, in the order SPEC.md section 6 (Doctor) lists them. */
export async function diagnose(ctx: CommandContext): Promise<DoctorResult> {
  const result: DoctorResult = { findings: [], lines: [] }
  let project: Project
  try {
    project = await loadProject(ctx.dir)
  } catch (error) {
    if (!(error instanceof GpuEngineError)) throw error
    result.findings.push(error.diagnostic)
    return result
  }
  result.lines.push(
    `pass  project: ${basename(project.modelFile)} and ${basename(project.evalFile)} load and pass the definition checks`,
  )

  const scanned = await scanTestReferences(project.dir)
  result.findings.push(...scanned)
  if (scanned.length === 0) result.lines.push('pass  level 1 scan: no code names the test folder')

  const lock = await checkDataStep(ctx, project, result)
  const gate = await checkGate(project, result)
  const weights = await checkWeightsBudget(project, result)
  await checkReport(project, { lock, gate, weights }, result)

  if (await isFolder(join(project.dir, 'dist'))) {
    await hook('ship checks', () => checkShip(project), result)
    if (project.evaluation.ship === undefined) {
      result.lines.push('note  ship checks: the eval file has no `ship`, so the file and size checks did not run')
    }
  } else result.lines.push('note  ship checks: no dist/ folder, nothing built to check')
  if (gate?.level === 3) await hook('level 3 checks', () => checkSeal(project), result)
  return result
}

/** Runs every static check and prints each finding with its code, why and fix. Exits 1 on any finding. */
export async function runDoctor(ctx: CommandContext): Promise<number> {
  const { findings, lines } = await diagnose(ctx)
  for (const line of lines) ctx.print(line)
  for (const finding of findings) ctx.printError(formatDiagnostic(finding))
  ctx.print(findings.length === 0 ? 'doctor: pass' : `doctor: ${plural(findings.length, 'finding')}`)
  return findings.length === 0 ? 0 : 1
}
