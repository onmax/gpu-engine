// The files a promotion writes and the promote workflow commits: atomic writes, and the scan that keeps test inputs
// out of them. SPEC.md section 6 (Promote, steps 7 and 8, and `promote --scan`) and section 7 (Level 3).

import { execFile } from 'node:child_process'
import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join, relative, sep } from 'node:path'
import { promisify } from 'node:util'
import type { CommandName } from '../types.ts'
import { GATE_FILE } from './gate.ts'
import { MODEL_CARD_FILE, REPORT_FILE, RESULTS_FILE, WEIGHTS_MODULE_FILE } from './report.ts'
import type { TestInputScan } from './sealed.ts'
import { SEALED_SUFFIX } from './sealed.ts'
import { TRIES_FILE } from './tries.ts'

export const READS_FILE = 'reads.jsonl'

/** The folder that holds the promoted weights. */
const WEIGHTS_FOLDER = 'weights'

/** Where the temporary files of a write go: inside the package, so a rename never crosses a file system. */
const TEMP_FOLDER = '.gpu-engine'

/** What the promote workflow adds to its commit, in that order: the weights folder, then single files. */
export const WORKFLOW_PATHS = [
  WEIGHTS_FOLDER,
  WEIGHTS_MODULE_FILE,
  GATE_FILE,
  REPORT_FILE,
  MODEL_CARD_FILE,
  RESULTS_FILE,
  READS_FILE,
  TRIES_FILE,
] as const

/**
 * The exit code of `promote --scan` after it repaired or reset the files the promote workflow commits. With 0 it is
 * the only code that confirms those files are safe to commit; a refusal or a crash exits 1 (SPEC.md section 6).
 */
export const SCAN_REPAIRED = 3

const run = promisify(execFile)
let tempCount = 0

/**
 * Writes every file to a temporary file in `.gpu-engine/` first, then renames each into place in the given order, so
 * a write stopped before the renames changes none of the files. Put the file that marks the write complete last.
 */
export async function writeAtomically(
  dir: string,
  files: readonly (readonly [string, string | Uint8Array])[],
): Promise<void> {
  await mkdir(join(dir, TEMP_FOLDER), { recursive: true })
  const staged: [string, string][] = []
  try {
    for (const [path, content] of files) {
      tempCount++
      const temp = join(dir, TEMP_FOLDER, `write-${process.pid}-${tempCount}.tmp`)
      staged.push([temp, join(dir, path)])
      await writeFile(temp, content)
    }
    for (const [temp, target] of staged) {
      await mkdir(dirname(target), { recursive: true })
      await rename(temp, target)
    }
  } finally {
    await Promise.all(staged.map(([temp]) => rm(temp, { force: true })))
  }
}

function slashed(path: string): string {
  return path.split(sep).join('/')
}

async function filesUnder(dir: string, folder: string): Promise<string[]> {
  try {
    const entries = await readdir(join(dir, folder), { withFileTypes: true, recursive: true })
    return entries
      .filter((entry) => entry.isFile())
      .map((entry) => slashed(relative(dir, join(entry.parentPath, entry.name))))
      .toSorted()
  } catch {
    return []
  }
}

async function readOptional(path: string): Promise<Buffer | undefined> {
  try {
    return await readFile(path)
  } catch {
    return undefined
  }
}

/** Every existing file the promote workflow commits, relative to the package. */
async function committedFiles(dir: string): Promise<string[]> {
  const found = await filesUnder(dir, WEIGHTS_FOLDER)
  for (const path of WORKFLOW_PATHS.slice(1)) if ((await readOptional(join(dir, path))) !== undefined) found.push(path)
  return found
}

/** The file at git `HEAD`, or `undefined` outside git or when `HEAD` has no such file. */
async function headVersion(dir: string, path: string): Promise<Buffer | undefined> {
  try {
    const { stdout } = await run('git', ['show', `HEAD:./${path}`], {
      cwd: dir,
      encoding: 'buffer',
      maxBuffer: 256 * 1024 * 1024,
    })
    return stdout
  } catch {
    return undefined
  }
}

/** Puts a file back to its version at git `HEAD`, or deletes it when `HEAD` has none. */
async function restore(dir: string, path: string): Promise<void> {
  const head = await headVersion(dir, path)
  if (head === undefined) await rm(join(dir, path), { force: true })
  else await writeAtomically(dir, [[path, head]])
}

/** `text` with every test file path taken out: they name the sets, and a reads row lists them. */
function withoutPaths(text: string, paths: readonly string[]): string {
  let rest = text
  for (const path of paths) rest = rest.replaceAll(path, '')
  return rest
}

/** The test file paths a lock entry names, each sealed one with and without `.enc`. */
export function testPaths(files: readonly string[]): string[] {
  const paths = new Set<string>()
  for (const file of files) {
    paths.add(file)
    if (file.endsWith(SEALED_SUFFIX)) paths.add(file.slice(0, -SEALED_SUFFIX.length))
  }
  // Longer paths first, so `main.jsonl.enc` goes before `main.jsonl` would leave `.enc` behind.
  return [...paths].toSorted((a, b) => b.length - a.length)
}

/** What a scan of the committed files found and repaired. */
export interface Cleaned {
  /** Distinct test inputs found. */
  readonly inputs: number
  /** Files that held one, in their path or their text. */
  readonly files: number
}

/**
 * Scans every file the promote workflow commits, path and text, for test inputs, leaving the test file paths out. A
 * line of a `.jsonl` file that holds one is removed; any other file that holds one is put back to git `HEAD`, or deleted
 * when `HEAD` has none. Prints nothing; the caller reports the counts.
 */
export async function cleanCommitted(dir: string, scan: TestInputScan, paths: readonly string[]): Promise<Cleaned> {
  const files = await committedFiles(dir)
  const rawJsonl = new Map<string, string>()
  const texts = new Map<string, string>()
  const names = new Map<string, string>()
  for (const file of files) {
    const raw = (await readFile(join(dir, file))).toString('utf8')
    if (file.endsWith('.jsonl')) rawJsonl.set(file, raw)
    texts.set(file, withoutPaths(raw, paths))
    names.set(file, withoutPaths(file, paths))
  }
  const inputs = scan([...names.values(), ...texts.values()])
  if (inputs === 0) return { inputs: 0, files: 0 }
  let repaired = 0
  for (const file of files) {
    const text = texts.get(file) ?? ''
    if (scan([names.get(file) ?? '']) > 0) {
      await rm(join(dir, file), { force: true })
      repaired++
    } else if (scan([text]) === 0) {
      continue
    } else if (file.endsWith('.jsonl')) {
      const original = (rawJsonl.get(file) ?? '').split('\n')
      const kept = original.filter((line) => scan([withoutPaths(line, paths)]) === 0)
      await writeAtomically(dir, [[file, kept.join('\n')]])
      repaired++
    } else {
      await restore(dir, file)
      repaired++
    }
  }
  return { inputs, files: repaired }
}

const commandNames: readonly CommandName[] = ['new', 'loop', 'promote', 'parity', 'inspect', 'doctor']
const readsKeys = ['at', 'kind', 'command', 'commit', 'files', 'examples', 'outcome']
const isoTime = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?Z$/u
const commitId = /^(?:[0-9a-f]{40}|[0-9a-f]{64}|none)$/u

/** Whether a `reads.jsonl` line is a well-formed reads row whose files are all among `paths`. */
export function isReadsRow(line: string, paths: readonly string[]): boolean {
  let row: unknown
  try {
    row = JSON.parse(line)
  } catch {
    return false
  }
  if (typeof row !== 'object' || row === null || Array.isArray(row)) return false
  const keys = Object.keys(row)
  if (keys.length !== readsKeys.length || !readsKeys.every((key) => keys.includes(key))) return false
  const field = (key: string): unknown => Object.entries(row).find(([name]) => name === key)?.[1]
  const at = field('at')
  const commit = field('commit')
  const files = field('files')
  const examples = field('examples')
  return (
    typeof at === 'string' &&
    isoTime.test(at) &&
    (field('kind') === 'digest' || field('kind') === 'examples') &&
    commandNames.some((name) => name === field('command')) &&
    typeof commit === 'string' &&
    commitId.test(commit) &&
    Array.isArray(files) &&
    files.every((file) => typeof file === 'string' && paths.includes(file)) &&
    typeof examples === 'number' &&
    Number.isSafeInteger(examples) &&
    examples >= 0 &&
    (field('outcome') === 'ok' || field('outcome') === 'failed')
  )
}

function nonEmptyLines(text: string): string[] {
  return text.split('\n').filter((line) => line.trim() !== '')
}

/**
 * When the scan cannot run: every committed file but `reads.jsonl` goes back to git `HEAD` (or is deleted), and
 * `reads.jsonl` keeps the lines `HEAD` has plus each other line that is a well-formed reads row over `paths`.
 */
export async function resetCommitted(dir: string, paths: readonly string[]): Promise<void> {
  for (const file of await committedFiles(dir)) if (file !== READS_FILE) await restore(dir, file)
  const current = await readOptional(join(dir, READS_FILE))
  if (current === undefined) return
  const head = nonEmptyLines((await headVersion(dir, READS_FILE))?.toString('utf8') ?? '')
  const known = new Set(head)
  const added = nonEmptyLines(current.toString('utf8')).filter((line) => !known.has(line) && isReadsRow(line, paths))
  const kept = [...head, ...added]
  await writeAtomically(dir, [[READS_FILE, kept.length === 0 ? '' : `${kept.join('\n')}\n`]])
}
