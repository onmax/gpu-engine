// The only module in src/ that opens data files. Refuses the test folder unless the guard calls it. Owner: H1.
// The guard (sealed.ts) claims the one handle that opens test files when it loads; a second claim throws, so no other
// module can open the test folder through this file (SPEC.md section 7, Reads and digests).

import { mkdir, readdir, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { engineError } from '../errors.ts'
import type { Example, Gold, ModelInput, Project } from '../types.ts'

/** The sealed folder, relative to the package. Only the guard opens files inside it. */
export const TEST_FOLDER = 'data/test'

/** The real path of `path`: symbolic links in its deepest existing ancestor resolved, the rest appended. */
async function canonical(path: string): Promise<string> {
  let existing = path
  const rest: string[] = []
  for (;;) {
    try {
      return join(await realpath(existing), ...rest)
    } catch {
      const parent = dirname(existing)
      if (parent === existing) return path
      rest.unshift(basename(existing))
      existing = parent
    }
  }
}

function isInside(child: string, parent: string): boolean {
  const rel = relative(parent, child)
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel))
}

/** Whether `path` (relative to the package) lands inside the test folder after resolving `..` and symbolic links. */
export async function isTestPath(project: Pick<Project, 'dir'>, path: string): Promise<boolean> {
  const target = await canonical(resolve(project.dir, path))
  return isInside(target, await canonical(resolve(project.dir, TEST_FOLDER)))
}

async function refuseTestPath(project: Pick<Project, 'dir'>, path: string): Promise<void> {
  if (await isTestPath(project, path)) {
    throw engineError(
      'DATA_TEST_READ',
      `refused to open ${path}: it is inside ${TEST_FOLDER}/, which only the guard opens`,
    )
  }
}

/** Reads a data file outside the test folder. Throws `DATA_TEST_READ` for a path inside it. */
export async function readDataFile(project: Pick<Project, 'dir'>, path: string): Promise<string> {
  await refuseTestPath(project, path)
  return readFile(resolve(project.dir, path), 'utf8')
}

/** Reads the bytes of a data file outside the test folder, for hashing. Throws `DATA_TEST_READ` inside it. */
export async function readDataBytes(project: Pick<Project, 'dir'>, path: string): Promise<Uint8Array> {
  await refuseTestPath(project, path)
  return readFile(resolve(project.dir, path))
}

/**
 * Writes a data file. `create` makes a new file and fails when the path exists, so it never rewrites data; it is the
 * one way to write inside the test folder (a generator writing the test set reads nothing). `replace` overwrites a
 * file outside the test folder, such as `data.lock.json`, and throws `DATA_TEST_READ` inside it.
 */
export async function writeDataFile(
  project: Pick<Project, 'dir'>,
  path: string,
  text: string | Uint8Array,
  mode: 'create' | 'replace',
): Promise<void> {
  if (mode === 'replace') await refuseTestPath(project, path)
  const target = resolve(project.dir, path)
  await mkdir(dirname(target), { recursive: true })
  await writeFile(target, text, { flag: mode === 'create' ? 'wx' : 'w' })
}

function globToRegExp(glob: string): RegExp {
  const escaped = glob
    .replaceAll(/[.+^${}()|[\]\\]/gu, '\\$&')
    .replaceAll('*', '[^/]*')
    .replaceAll('?', '[^/]')
  return new RegExp(`^${escaped}$`, 'u')
}

/**
 * The files a set pattern such as `data/dev/*.jsonl` names, relative to the package, sorted. Wildcards (`*`, `?`) are
 * allowed in the file name only. Lists names without opening anything, so it works on the test folder too.
 */
export async function listSetFiles(project: Pick<Project, 'dir'>, pattern: string): Promise<string[]> {
  const folder = dirname(pattern)
  if (/[*?]/u.test(folder)) {
    throw engineError(
      'DEFINE_SET_FOLDER',
      `set pattern '${pattern}' has a wildcard in its folder; use one folder per set`,
    )
  }
  const match = globToRegExp(basename(pattern))
  let entries
  try {
    entries = await readdir(resolve(project.dir, folder), { withFileTypes: true })
  } catch {
    return []
  }
  return entries
    .filter((entry) => entry.isFile() && match.test(entry.name))
    .map((entry) => `${folder}/${entry.name}`)
    .toSorted()
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isFlags(value: unknown): value is Readonly<Record<string, readonly boolean[]>> {
  return (
    isRecord(value) &&
    Object.values(value).every((flags) => Array.isArray(flags) && flags.every((flag) => typeof flag === 'boolean'))
  )
}

function stringList(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  const items: unknown[] = value
  return items.every((item) => typeof item === 'string') ? items.filter((item) => typeof item === 'string') : undefined
}

function isGold(value: unknown): value is Gold {
  if (typeof value === 'string') return true
  if (!Array.isArray(value)) return false
  return value.every((item) => typeof item === 'string') || value.every((item) => typeof item === 'number')
}

/** One data row, or `undefined` when the line is not JSON or not `{ input, gold, expect?, group?, vocab? }`. */
export function parseRow(line: string): Example | undefined {
  let value: unknown
  try {
    value = JSON.parse(line)
  } catch {
    return undefined
  }
  if (!isRecord(value) || !isGold(value.gold)) return undefined
  const { gold, expect, group } = value
  if (group !== undefined && typeof group !== 'string') return undefined
  const vocab = value.vocab === undefined ? undefined : stringList(value.vocab)
  if (value.vocab !== undefined && vocab === undefined) return undefined
  let input: ModelInput
  if (typeof value.input === 'string') input = value.input
  else if (isRecord(value.input) && typeof value.input.text === 'string') {
    const { text, flags } = value.input
    if (flags !== undefined && !isFlags(flags)) return undefined
    input = flags === undefined ? { text } : { text, flags }
  } else return undefined
  return {
    input,
    gold,
    ...(expect === undefined ? {} : { expect }),
    ...(group === undefined ? {} : { group }),
    ...(vocab === undefined ? {} : { vocab }),
  }
}

/** The non-empty lines of a JSONL file with their 1-based line numbers. */
export function rowLines(text: string): { readonly line: number; readonly text: string }[] {
  return text
    .split('\n')
    .map((line, index) => ({ line: index + 1, text: line.trim() }))
    .filter((row) => row.text !== '')
}

/** Decodes a JSONL file. Throws `DATA_ROW_INVALID` with the file and line, never the row. */
export function parseRows(file: string, text: string): Example[] {
  return rowLines(text).map(({ line, text: row }) => {
    const example = parseRow(row)
    if (example === undefined) {
      throw engineError('DATA_ROW_INVALID', `${file}:${line} is not a JSON { input, gold } row`, { file, line })
    }
    return example
  })
}

/** Reads and decodes a data file outside the test folder. */
export async function readExamples(project: Pick<Project, 'dir'>, path: string): Promise<Example[]> {
  return parseRows(path, await readDataFile(project, path))
}

/** The handle that opens files inside the test folder. Only the guard holds it. */
export interface TestFiles {
  read(project: Pick<Project, 'dir'>, path: string): Promise<Uint8Array>
  /** Deletes a test file: `promote --seal` removes the plaintext once its sealed copy is written. */
  remove(project: Pick<Project, 'dir'>, path: string): Promise<void>
}

let testFilesClaimed = false

/** Hands the one test folder handle to the guard (sealed.ts claims it when it loads). A second claim throws. */
export function claimTestFiles(): TestFiles {
  if (testFilesClaimed) {
    throw engineError('DATA_TEST_READ', 'the test folder handle is already held by the guard in src/harness/sealed.ts')
  }
  testFilesClaimed = true
  return {
    read: (project, path) => readFile(resolve(project.dir, path)),
    remove: (project, path) => rm(resolve(project.dir, path)),
  }
}
