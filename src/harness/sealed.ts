// The test-set guard: digests for any command, counted reads for `promote`, and the level 1 scan. Owner: H1
// (level 3 decrypt path: H5). SPEC.md sections 7 (Reads and digests) and 8.

import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { appendFile, readdir, readFile } from 'node:fs/promises'
import { basename, extname, join, relative, sep } from 'node:path'
import { promisify } from 'node:util'
import { diagnostic, engineError } from '../errors.ts'
import type { CommandContext, Diagnostic, Example, ModelInput, Project, ReadsRow } from '../types.ts'
import { claimTestFiles, listSetFiles, parseRow, parseRows, rowLines } from './io.ts'

const testFiles = claimTestFiles()
const decoder = new TextDecoder()

/** Hashes, counts and fingerprints of the test set. Never text. */
export interface SealedDigest {
  /** SHA-256 per test file, keyed by its path relative to the package. */
  readonly files: Readonly<Record<string, string>>
  /** Non-empty rows per file. */
  readonly examples: Readonly<Record<string, number>>
  /** Rows per file that are not JSON or not `{ input, gold }`. */
  readonly invalid: Readonly<Record<string, number>>
  /** Sorted, distinct fingerprints of every input text, group name and vocabulary word. */
  readonly fingerprints: {
    readonly inputs: readonly string[]
    readonly groups: readonly string[]
    readonly vocabulary: readonly string[]
  }
}

/** Lowercased, runs of whitespace collapsed to one space, trimmed. */
export function normalize(text: string): string {
  return text.toLowerCase().replaceAll(/\s+/gu, ' ').trim()
}

/** The first 16 hex characters of the SHA-256 of `normalize(text)`. */
export function fingerprint(text: string): string {
  return createHash('sha256').update(normalize(text)).digest('hex').slice(0, 16)
}

/** The text of a model input. */
export function inputText(input: ModelInput): string {
  return typeof input === 'string' ? input : input.text
}

function sha256(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

const run = promisify(execFile)

async function headCommit(dir: string): Promise<string> {
  try {
    const { stdout } = await run('git', ['rev-parse', 'HEAD'], { cwd: dir })
    return stdout.trim()
  } catch {
    return 'none'
  }
}

async function logRead(
  ctx: CommandContext,
  project: Project,
  row: Pick<ReadsRow, 'kind' | 'files' | 'examples' | 'outcome'>,
) {
  const entry: ReadsRow = {
    at: new Date().toISOString(),
    kind: row.kind,
    command: ctx.command,
    commit: await headCommit(project.dir),
    files: row.files,
    examples: row.examples,
    outcome: row.outcome,
  }
  await appendFile(join(project.dir, 'reads.jsonl'), `${JSON.stringify(entry)}\n`)
}

function sorted(values: Set<string>): string[] {
  return [...values].toSorted()
}

/** Digest of the test set for any command. Opens the files inside the guard and logs a `digest` line. */
export async function digestSealed(ctx: CommandContext, project: Project): Promise<SealedDigest> {
  const files = await listSetFiles(project, project.evaluation.sets.test.path)
  const vocabulary = project.evaluation.data.vocabulary
  const hashes: Record<string, string> = {}
  const examples: Record<string, number> = {}
  const invalid: Record<string, number> = {}
  const inputs = new Set<string>()
  const groups = new Set<string>()
  const words = new Set<string>()
  let touched = 0
  let outcome: ReadsRow['outcome'] = 'failed'
  try {
    for (const file of files) {
      const bytes = await testFiles.read(project, file)
      hashes[file] = sha256(bytes)
      const rows = rowLines(decoder.decode(bytes))
      examples[file] = rows.length
      let unparsed = 0
      for (const { line, text } of rows) {
        touched++
        const example = parseRow(text)
        if (example === undefined) {
          unparsed++
          continue
        }
        inputs.add(fingerprint(inputText(example.input)))
        if (example.group !== undefined) groups.add(fingerprint(example.group))
        if (vocabulary === undefined) continue
        let declared: readonly string[]
        try {
          declared = vocabulary(example)
        } catch {
          // The original error could quote the example, so only the place is reported.
          throw new Error(`the dataset's vocabulary function threw on ${file}:${line}`)
        }
        for (const word of declared) words.add(fingerprint(word))
      }
      invalid[file] = unparsed
    }
    outcome = 'ok'
  } finally {
    await logRead(ctx, project, { kind: 'digest', files, examples: touched, outcome })
  }
  return {
    files: hashes,
    examples,
    invalid,
    fingerprints: { inputs: sorted(inputs), groups: sorted(groups), vocabulary: sorted(words) },
  }
}

/**
 * Reads the test set: examples per named set (one file is one set, named after the file). Throws `DATA_TEST_READ`
 * unless the command is `promote` without `--verify`. Every read appends an `examples` line to `reads.jsonl`.
 */
export async function readSealed(ctx: CommandContext, project: Project): Promise<Record<string, Example[]>> {
  if (ctx.command !== 'promote' || ctx.flags.verify === true) {
    const command = ctx.command === 'promote' ? 'promote --verify' : ctx.command
    throw engineError('DATA_TEST_READ', `\`${command}\` asked to read the test set; only \`promote\` reads it`)
  }
  const files = await listSetFiles(project, project.evaluation.sets.test.path)
  const sets: Record<string, Example[]> = {}
  let decoded = 0
  let outcome: ReadsRow['outcome'] = 'failed'
  try {
    for (const file of files) {
      const rows = parseRows(file, decoder.decode(await testFiles.read(project, file)))
      sets[basename(file, extname(file))] = rows
      decoded += rows.length
    }
    outcome = 'ok'
  } finally {
    await logRead(ctx, project, { kind: 'examples', files, examples: decoded, outcome })
  }
  return sets
}

const codeExtensions = new Set(['.ts', '.mts', '.cts', '.tsx', '.js', '.mjs', '.cjs', '.jsx', '.vue', '.svelte'])
const skippedFolders = new Set(['node_modules', 'dist', '.git', '.gpu-engine'])
/** `data/test` with either slash, not inside a longer name. */
const folderPath = /(?<![\p{L}\p{N}_-])data[\\/]+test(?![\p{L}\p{N}_-])/iu
/** The segments `'data', 'test'` side by side, as in `join('data', 'test')`. */
const folderSegments = /(['"`])data\1\s*,\s*(['"`])test\2/iu
/** The one allowed occurrence: the `sealed('data/test/...')` call in an eval file. */
const sealedCall = /\bsealed\(\s*(['"`])data\/test\/[^'"`\n]*\1\s*\)/gu

async function codeFiles(root: string, dir: string, found: string[]): Promise<string[]> {
  const entries = await readdir(dir, { withFileTypes: true })
  for (const entry of entries.toSorted((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))) {
    const path = join(dir, entry.name)
    if (entry.isDirectory()) {
      if (!skippedFolders.has(entry.name)) await codeFiles(root, path, found)
    } else if (entry.isFile() && codeExtensions.has(extname(entry.name))) {
      found.push(relative(root, path).split(sep).join('/'))
    }
  }
  return found
}

/**
 * Level 1: every line of the package's code files that names the test folder, as `DATA_TEST_READ` with file and
 * line. The `sealed('data/test/...')` call in a `*.eval.ts` file is the only allowed occurrence.
 */
export async function scanTestReferences(dir: string): Promise<Diagnostic[]> {
  const found: Diagnostic[] = []
  for (const file of await codeFiles(dir, dir, [])) {
    const evalFile = file.endsWith('.eval.ts')
    const lines = (await readFile(join(dir, file), 'utf8')).split('\n')
    for (const [index, text] of lines.entries()) {
      const rest = evalFile ? text.replaceAll(sealedCall, '') : text
      if (!folderPath.test(rest) && !folderSegments.test(rest)) continue
      const line = index + 1
      found.push(diagnostic('DATA_TEST_READ', `${file}:${line} names the test folder`, { file, line }))
    }
  }
  return found
}
