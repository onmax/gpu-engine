// The dev-only tries log (SPEC.md section 6, Tries log). Owner: H3.

import { appendFile } from 'node:fs/promises'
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
  const allowed = new Set<string>(TRIES_KEYS)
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

/** Appends one row to `tries.jsonl`, keys in the closed-list order. Rejects any key matching /test/i with `DATA_TEST_PRINTED`. */
export async function appendTry(project: Pick<Project, 'dir'>, row: TriesRow): Promise<void> {
  checkTriesRow(row)
  const ordered = Object.fromEntries(TRIES_KEYS.map((key) => [key, row[key]]))
  await appendFile(join(project.dir, TRIES_FILE), `${JSON.stringify(ordered)}\n`)
}
