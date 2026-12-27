// Gate lines: floors against the promoted scores, budgets, data hashes (SPEC.md section 6, Gate). Owner: H3.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { brotliCompress, brotliCompressSync, constants } from 'node:zlib'
import * as v from 'valibot'
import { engineError } from '../errors.ts'
import type { Budgets, GateFile, GateLine, Project, ScoreTable } from '../types.ts'
import { isMissingFile } from './io.ts'
import { finite, object, readJson, record } from './json.ts'

export const GATE_FILE = 'gate.json'

/** `gate.json` as `promote` and `promote --seal` write it: two-space indent, final newline. */
export function gateText(gate: GateFile): string {
  return `${JSON.stringify(gate, null, 2)}\n`
}

/** A package without `gate.json`: levels 1 and 2 on, nothing promoted. */
export const NO_GATE_FILE: GateFile = { level: 2, promoted: null }

/** A score this close under its floor still passes: float sums of the same scores can differ in the last bits. */
const EPSILON = 1e-9

export interface GateInput {
  readonly noise: number
  readonly budgets: Budgets
  readonly promoted: GateFile['promoted']
  /** The scored splits: dev in `loop`, dev and test in `promote`. */
  readonly scores: { readonly dev: ScoreTable; readonly test?: ScoreTable }
  /** Highest minus lowest seed's best dev score, printed next to `noise`. */
  readonly spread: number
  readonly brotliBytes: number
  readonly macsPerToken: number
  /** Data files compared with `data.lock.json`, and the ones that no longer match. */
  readonly data: { readonly files: number; readonly changed: readonly string[] }
}

const brotliCompressAsync = promisify(brotliCompress)
const BROTLI_OPTIONS = { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }

/** Brotli bytes at quality 11, the size every budget and report uses. */
export function brotliSize(bytes: Uint8Array): number {
  return brotliCompressSync(bytes, BROTLI_OPTIONS).length
}

/** Asynchronous {@link brotliSize}, running on libuv's threadpool so multiple files compress in parallel. */
export async function brotliSizeAsync(bytes: Uint8Array): Promise<number> {
  return (await brotliCompressAsync(bytes, BROTLI_OPTIONS)).length
}

const score = (value: number) => value.toFixed(3)

function floorLines(
  split: 'dev' | 'test',
  table: ScoreTable,
  promoted: Readonly<Record<string, number>> | undefined,
  input: GateInput,
): GateLine[] {
  const lines: GateLine[] = []
  const margin = `noise ${score(input.noise)}, seed spread ${score(input.spread)}`
  for (const [set, scores] of Object.entries(table)) {
    const name = `floor ${split} ${set}`
    const floor = promoted !== undefined && Object.hasOwn(promoted, set) ? promoted[set] : undefined
    if (floor === undefined) {
      lines.push({ name, pass: true, detail: `model ${score(scores.model)}, nothing promoted yet (${margin})` })
      continue
    }
    const pass = scores.model >= floor - input.noise - EPSILON
    const detail = `model ${score(scores.model)} >= promoted ${score(floor)} - noise = ${score(floor - input.noise)} (${margin})`
    lines.push(pass ? { name, pass, detail } : { name, pass, detail, code: 'GATE_FLOOR_FAILED' })
  }
  for (const [set, floor] of Object.entries(promoted ?? {})) {
    if (Object.hasOwn(table, set)) continue
    const detail = `promoted ${score(floor)}, but the set has no score now`
    lines.push({ name: `floor ${split} ${set}`, pass: false, detail, code: 'GATE_FLOOR_FAILED' })
  }
  return lines
}

/** Every gate line for a scored candidate. On the first promotion every floor line passes. */
export function gateLines(input: GateInput): GateLine[] {
  const { budgets, promoted, scores } = input
  const lines = floorLines('dev', scores.dev, promoted?.dev, input)
  if (scores.test !== undefined) lines.push(...floorLines('test', scores.test, promoted?.test, input))
  const bytes = input.brotliBytes <= budgets.brotliBytes
  const bytesDetail = `weights ${input.brotliBytes} Brotli bytes <= budgets.brotliBytes ${budgets.brotliBytes}`
  lines.push(
    bytes
      ? { name: 'budget bytes', pass: true, detail: bytesDetail }
      : { name: 'budget bytes', pass: false, detail: bytesDetail, code: 'BUDGET_BYTES_EXCEEDED' },
  )
  const macs = input.macsPerToken <= budgets.macsPerToken
  const macsDetail = `${input.macsPerToken} multiply-adds per token <= budgets.macsPerToken ${budgets.macsPerToken}`
  lines.push(
    macs
      ? { name: 'budget macs', pass: true, detail: macsDetail }
      : { name: 'budget macs', pass: false, detail: macsDetail, code: 'DEFINE_BUDGET_EXCEEDED' },
  )
  const { files, changed } = input.data
  lines.push(
    changed.length === 0
      ? { name: 'data', pass: true, detail: `${files} files match data.lock.json` }
      : {
          name: 'data',
          pass: false,
          detail: `${changed.length} of ${files} files differ from data.lock.json: ${changed.join(', ')}`,
          code: 'DATA_HASH_CHANGED',
        },
  )
  return lines
}

/** Whether every line passes. */
export function gatePasses(lines: readonly GateLine[]): boolean {
  return lines.every((line) => line.pass)
}

/** A gate line as the CLI prints it. */
export function formatGateLine(line: GateLine): string {
  const code = line.code === undefined ? '' : ` [${line.code}]`
  return `${line.pass ? 'pass' : 'FAIL'}  ${line.name}: ${line.detail}${code}`
}

function invalid(reason: string): never {
  throw engineError('GATE_FILE_INVALID', `${GATE_FILE}: ${reason}`, { file: GATE_FILE })
}

const scores = record(finite)

const gateFileSchema: v.GenericSchema<unknown, GateFile> = object({
  level: v.picklist([1, 2, 3]),
  promoted: v.nullable(
    object({
      at: v.string(),
      commit: v.string(),
      weights: v.string(),
      definition: v.string(),
      dev: scores,
      test: scores,
    }),
  ),
})

/** Why a gate.json field is wrong, from the field `readJson` names. */
function invalidReason(field: string | undefined): string {
  if (field === undefined) return 'not JSON'
  if (field === '') return 'not an object'
  if (field === 'level') return 'level must be 1, 2 or 3'
  if (field === 'promoted') return 'promoted must be null or an object'
  const key = field.split('.')[1] ?? ''
  if (key === 'dev' || key === 'test') return `promoted.${key} must map each set to a score`
  return `promoted.${key} must be a string`
}

/** Parses `gate.json` text. Throws `GATE_FILE_INVALID` naming the first field that is wrong. */
export function parseGateFile(text: string): GateFile {
  const result = readJson(gateFileSchema, text)
  return result.ok ? result.value : invalid(invalidReason(result.field))
}

/** The package's `gate.json`, or level 2 with nothing promoted when the file does not exist. */
export async function readGateFile(project: Pick<Project, 'dir'>): Promise<GateFile> {
  let text: string
  try {
    text = await readFile(join(project.dir, GATE_FILE), 'utf8')
  } catch (error) {
    if (isMissingFile(error)) return NO_GATE_FILE
    throw error
  }
  return parseGateFile(text)
}
