// The only module in src/ that opens data files. Refuses the test folder unless the guard calls it. Owner: H1.
// The guard (sealed.ts) claims the one handle that opens test files when it loads; a second claim throws, so no other
// module can open the test folder through this file (SPEC.md section 7, Reads and digests).

import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { glob, mkdir, readdir, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { promisify } from 'node:util'
import * as v from 'valibot'
import { engineError } from '../errors.ts'
import type { Example, Project } from '../types.ts'
import { object, readJson, record } from './json.ts'

/** The sealed folder, relative to the package. Only the guard opens files inside it. */
export const TEST_FOLDER = 'data/test'

const runGit = promisify(execFile)

/** Lowercase hex SHA-256 of `data`. */
export function sha256(data: Uint8Array | string): string {
  return createHash('sha256').update(data).digest('hex')
}

/** True when a filesystem error is `ENOENT`. */
export function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

/** Reads a non-data harness file (report, weights, parity), returning `undefined` when missing. */
export async function readOptional(path: string): Promise<Uint8Array | undefined> {
  try {
    return await readFile(path)
  } catch (error) {
    if (isMissingFile(error)) return undefined
    throw error
  }
}

/** Reads a non-data harness text file (report, lock, log), returning `undefined` when missing. */
export async function readOptionalText(path: string): Promise<string | undefined> {
  try {
    return await readFile(path, 'utf8')
  } catch (error) {
    if (isMissingFile(error)) return undefined
    throw error
  }
}

/** Git `HEAD` commit hash for `dir`, or `'none'` outside a git repository. */
export async function headCommit(dir: string): Promise<string> {
  try {
    const { stdout } = await runGit('git', ['rev-parse', 'HEAD'], { cwd: dir })
    return stdout.trim()
  } catch {
    return 'none'
  }
}

/** The real path of `path`: symbolic links in its deepest existing ancestor resolved, the rest appended. */
export async function canonical(path: string): Promise<string> {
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

export function isInside(child: string, parent: string): boolean {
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

/**
 * The files a set pattern such as `data/dev/*.jsonl` names, relative to the package, sorted. `fs.glob` lists a single
 * directory without opening files. Only the set's own `*` and `?` wildcards are interpreted in the filename.
 */
export async function listSetFiles(project: Pick<Project, 'dir'>, pattern: string): Promise<string[]> {
  const folder = dirname(pattern)
  if (/[*?]/u.test(folder)) {
    throw engineError(
      'DEFINE_SET_FOLDER',
      `set pattern '${pattern}' has a wildcard in its folder; use one folder per set`,
    )
  }
  const cwd = resolve(project.dir, folder)
  const name = basename(pattern)
  const source = name
    .replaceAll(/[.+^${}()|[\]\\]/gu, '\\$&')
    .replaceAll('*', '[^/]*')
    .replaceAll('?', '[^/]')
  const match = new RegExp(`^${source}$`, 'u')
  const files: string[] = []
  for await (const entry of glob(name.startsWith('.') ? '.*' : '*', { cwd, withFileTypes: true })) {
    if (entry.isFile() && match.test(entry.name)) files.push(`${folder}/${entry.name}`)
  }
  return files.toSorted()
}

/** Whether a folder of the package holds any file, a dotfile included. Reads names only. */
export async function hasAnyFile(project: Pick<Project, 'dir'>, folder: string): Promise<boolean> {
  try {
    return (await readdir(resolve(project.dir, folder), { withFileTypes: true })).some((entry) => entry.isFile())
  } catch {
    return false
  }
}

const rowSchema: v.GenericSchema<unknown, Example> = object({
  input: v.union([v.string(), object({ text: v.string(), flags: v.optional(record(v.array(v.boolean()))) })]),
  gold: v.union([v.string(), v.array(v.string()), v.array(v.number())]),
  expect: v.optional(v.unknown()),
  group: v.optional(v.string()),
  vocab: v.optional(v.array(v.string())),
})

/** One data row, or `undefined` when the line is not JSON or not `{ input, gold, expect?, group?, vocab? }`. */
export function parseRow(line: string): Example | undefined {
  const result = readJson(rowSchema, line)
  return result.ok ? result.value : undefined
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
