// The dev-only tries log (SPEC.md section 6, Tries log). Owner: H3.

import { open, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { engineError } from '../errors.ts'
import type { Project, TriesRow } from '../types.ts'

export const TRIES_FILE = 'tries.jsonl'

/** The closed key list of a tries row, in the order a row is written. */
export const TRIES_KEYS = [
  'at',
  'commit',
  'dirty',
  'idea',
  'status',
  'definition',
  'seeds',
  'dev',
  'devScore',
  'devSpread',
  'brotliBytes',
  'macsPerToken',
  'trainSeconds',
  'gate',
] as const satisfies readonly (keyof TriesRow)[]

/** The one optional key, written after the closed list and only on a try where a seed diverged. */
const OPTIONAL_KEY = 'diverged' satisfies keyof TriesRow

/** The row's keys in written order: the closed list, then `diverged` when the row has it. */
function ordered(row: TriesRow): Record<string, unknown> {
  const keys: readonly (keyof TriesRow)[] = row.diverged === undefined ? TRIES_KEYS : [...TRIES_KEYS, OPTIONAL_KEY]
  return Object.fromEntries(keys.map((key) => [key, row[key]]))
}

/** Every key of `value` at any depth, with its path. */
function keyPaths(value: unknown, path: string, found: string[]): string[] {
  if (Array.isArray(value)) {
    for (const [index, item] of value.entries()) keyPaths(item, `${path}[${index}]`, found)
  } else if (typeof value === 'object' && value !== null) {
    for (const [key, item] of Object.entries(value)) {
      const at = path === '' ? key : `${path}.${key}`
      found.push(at)
      keyPaths(item, at, found)
    }
  }
  return found
}

/**
 * Throws unless `row` is a tries row: `DATA_TEST_PRINTED` for any key matching /test/i at any depth, a TypeError for
 * a key outside the closed list or a missing one.
 */
export function checkTriesRow(row: unknown): asserts row is TriesRow {
  const paths = keyPaths(row, '', [])
  const testKeys = paths.filter((path) => /test/iu.test(path.split('.').at(-1) ?? ''))
  if (testKeys.length > 0) {
    throw engineError('DATA_TEST_PRINTED', `a tries row may not hold test fields; refused keys: ${testKeys.join(', ')}`)
  }
  const keys = typeof row === 'object' && row !== null ? Object.keys(row) : []
  const allowed = new Set<string>([...TRIES_KEYS, OPTIONAL_KEY])
  const extra = keys.filter((key) => !allowed.has(key))
  const missing = TRIES_KEYS.filter((key) => !keys.includes(key))
  if (extra.length > 0 || missing.length > 0) {
    const parts = [
      ...(extra.length > 0 ? [`unknown keys: ${extra.join(', ')}`] : []),
      ...(missing.length > 0 ? [`missing keys: ${missing.join(', ')}`] : []),
    ]
    throw new TypeError(`a tries row has the closed key list ${TRIES_KEYS.join(', ')}; ${parts.join('; ')}`)
  }
}

/**
 * Appends one row to `tries.jsonl`, keys in the closed-list order. Rejects any key matching /test/i with
 * `DATA_TEST_PRINTED`. When the file's last byte is not a line break, the row starts on a new line, so the last row keeps
 * its bytes and stays a line of its own. Only the last byte is read, and the row goes out in one append-mode write.
 */
export async function appendTry(project: Pick<Project, 'dir'>, row: TriesRow): Promise<void> {
  checkTriesRow(row)
  const handle = await open(join(project.dir, TRIES_FILE), 'a+')
  try {
    const { size } = await handle.stat()
    const last = Buffer.alloc(1)
    if (size > 0) await handle.read(last, 0, 1, size - 1)
    const start = size > 0 && last[0] !== 0x0a ? '\n' : ''
    const record = Buffer.from(`${start}${JSON.stringify(ordered(row))}\n`)
    const { bytesWritten } = await handle.write(record)
    if (bytesWritten !== record.length) {
      throw new Error(`Incomplete append to ${TRIES_FILE}: wrote ${bytesWritten} of ${record.length} bytes`)
    }
  } finally {
    await handle.close()
  }
}

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

/** One parsed line of `tries.jsonl`: its 1-based line number and row. */
interface TriesLine {
  readonly line: number
  readonly row: TriesRow
}

/** The row on one line of `tries.jsonl`, or why it is not one. */
function triesRow(line: string): TriesRow | string {
  let row: unknown
  try {
    row = JSON.parse(line)
  } catch {
    return 'it is not JSON'
  }
  try {
    checkTriesRow(row)
  } catch (error) {
    return error instanceof Error ? error.message : String(error)
  }
  return row.status === null || row.status === 'kept' || row.status === 'dropped'
    ? row
    : 'its status is not kept, dropped or null'
}

/** Parses `tries.jsonl` text. A line that is not a tries row, such as half a line a killed `loop` left, is `PROJECT_STATE_INVALID`. */
export function parseTries(text: string): TriesLine[] {
  const found: TriesLine[] = []
  for (const [index, line] of text.split('\n').entries()) {
    if (line.trim() === '') continue
    const row = triesRow(line)
    if (typeof row === 'string') {
      const message = `line ${index + 1} of ${TRIES_FILE} is not a tries row: ${row}`
      throw engineError('PROJECT_STATE_INVALID', message, { file: TRIES_FILE, line: index + 1 })
    }
    found.push({ line: index + 1, row })
  }
  return found
}

/** The rows of `tries.jsonl`, none when it does not exist, else `PROJECT_STATE_INVALID` at the first broken line. */
export async function readTries(project: Pick<Project, 'dir'>): Promise<TriesRow[]> {
  try {
    return parseTries(await readFile(join(project.dir, TRIES_FILE), 'utf8')).map(({ row }) => row)
  } catch (error) {
    if (isMissingFile(error)) return []
    throw error
  }
}

/**
 * Sets the `status` of the last row of `tries.jsonl`, once: `CLI_FLAG_INVALID` when there is no row or the last row
 * already has a status, `PROJECT_STATE_INVALID` when a line is not a tries row, and the file is left as it was. Every
 * other row and field keeps its bytes.
 */
export async function markLastTry(project: Pick<Project, 'dir'>, status: 'kept' | 'dropped'): Promise<TriesRow> {
  const path = join(project.dir, TRIES_FILE)
  const none = () =>
    engineError('CLI_FLAG_INVALID', `--mark needs a try to mark, and ${TRIES_FILE} has none; run a try first`)
  let text: string
  try {
    text = await readFile(path, 'utf8')
  } catch (error) {
    if (isMissingFile(error)) throw none()
    throw error
  }
  const last = parseTries(text).at(-1)
  if (last === undefined) throw none()
  const { row } = last
  if (row.status !== null) {
    throw engineError('CLI_FLAG_INVALID', `the last try is already marked ${row.status}; --mark sets a status once`)
  }
  const marked: TriesRow = { ...row, status }
  const lines = text.split('\n')
  lines[last.line - 1] = JSON.stringify(ordered(marked))
  await writeFile(path, lines.join('\n'))
  return marked
}
