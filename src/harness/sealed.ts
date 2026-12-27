// The test-set guard: digests for any command, counted reads for `promote`, and the level 1 scan. Owner: H1
// (level 3 sealing and decrypt path: H5). SPEC.md sections 7 (Reads and digests, Level 3) and 8.

import { createCipheriv, createDecipheriv, randomBytes } from 'node:crypto'
import { appendFile, readdir, readFile } from 'node:fs/promises'
import { basename, extname, join, relative, sep } from 'node:path'
import { diagnostic, engineError } from '../errors.ts'
import type { CommandContext, Diagnostic, Example, ModelInput, Project, ReadsRow } from '../types.ts'
import { claimTestFiles, headCommit, listSetFiles, parseRow, parseRows, rowLines, sha256, writeDataFile } from './io.ts'

const testFiles = claimTestFiles()
const decoder = new TextDecoder()

/** Hashes, counts and fingerprints of the test set. Never text. */
export interface SealedDigest {
  /** SHA-256 per test file, keyed by its path relative to the package. A sealed file is hashed as it is stored. */
  readonly files: Readonly<Record<string, string>>
  /** The sealed (`.enc`) files among `files`. Their rows are not counted and not fingerprinted. */
  readonly sealed: readonly string[]
  /** Non-empty rows per plaintext file. */
  readonly examples: Readonly<Record<string, number>>
  /** Rows per file that are not JSON or not `{ input, gold }`. */
  readonly invalid: Readonly<Record<string, number>>
  /** Sorted, distinct fingerprints of every input text, group name and `vocab` word. */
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
  return sha256(normalize(text)).slice(0, 16)
}

/** The text of a model input. */
export function inputText(input: ModelInput): string {
  return typeof input === 'string' ? input : input.text
}

/** Test inputs shorter than this after normalising are not scanned: they look like ordinary words and numbers. */
export const SCAN_MIN_LENGTH = 8

/** How many distinct test inputs appear in `texts`. */
export type TestInputScan = (texts: readonly string[]) => number

/** A double-quoted string literal with its escapes, as `JSON.stringify` writes one, read from `lastIndex`. */
const stringLiteral = /"(?:[^"\\\n]|\\.)*"/uy

/**
 * `text`, and the decoded value of each JSON string literal in it that holds an escape, nested literals included. A
 * literal is read from every quote, not from quotes paired across the text, so a stray quote in prose before the JSON
 * does not shift the pairs.
 */
function decodedTexts(text: string): string[] {
  const found = [text]
  const firstBackslash = text.indexOf('\\')
  if (firstBackslash === -1) return found
  const firstQuote = text.indexOf('"')
  if (firstQuote === -1) return found
  let backslash = firstBackslash > firstQuote ? firstBackslash : text.indexOf('\\', firstQuote + 1)
  let lastQuote = -1
  let scanBackFloor = firstQuote
  while (backslash !== -1) {
    let quote = -1
    for (let i = backslash - 1; i >= scanBackFloor; i--) {
      if (text.charCodeAt(i) === 34) {
        quote = i
        break
      }
    }
    scanBackFloor = backslash + 1
    if (quote !== -1 && quote > lastQuote) {
      lastQuote = quote
      stringLiteral.lastIndex = quote
      const literal = stringLiteral.exec(text)?.[0]
      if (literal !== undefined && literal.includes('\\')) {
        let value: unknown
        try {
          value = JSON.parse(literal)
        } catch {
          // Not a JSON escape (`\x`, say): the raw text is scanned already.
          value = undefined
        }
        if (typeof value === 'string') found.push(...decodedTexts(value))
      }
    }
    backslash = text.indexOf('\\', backslash + 1)
  }
  return found
}

const HASH_BASE = 65_599
const HASH_BASE_POW7 = (() => {
  let pow = 1
  for (let i = 0; i < SCAN_MIN_LENGTH - 1; i++) pow = Math.imul(pow, HASH_BASE)
  return pow
})()
const BITSET_SHIFT = 14
const BITSET_WORDS = 1 << (32 - BITSET_SHIFT - 5)

interface IndexedInput {
  readonly id: number
  readonly text: string
}

function hashPrefix(text: string): number {
  let hash = 0
  for (let i = 0; i < SCAN_MIN_LENGTH; i++) {
    hash = (Math.imul(hash, HASH_BASE) + text.charCodeAt(i)) | 0
  }
  return hash
}

function bitSlot(hash: number): number {
  return Math.imul(hash, 0x9e3779b1) >>> BITSET_SHIFT
}

/**
 * The scan every outgoing string of `promote` goes through: returns how many distinct test inputs appear in `texts`,
 * comparing lowercased text with whitespace collapsed. Each JSON string literal in a text is decoded and scanned too,
 * so an input with quotes, backslashes or line breaks is found after `JSON.stringify` escaped them. Inputs shorter
 * than `SCAN_MIN_LENGTH` are not scanned.
 */
export function testInputScanner(sets: Readonly<Record<string, readonly Example[]>>): TestInputScan {
  const unique = new Set<string>()
  for (const examples of Object.values(sets)) {
    for (const example of examples) {
      const text = normalize(inputText(example.input))
      if (text.length >= SCAN_MIN_LENGTH) unique.add(text)
    }
  }
  const total = unique.size
  if (total === 0) return () => 0

  const bitset = new Uint32Array(BITSET_WORDS)
  const buckets = new Map<number, IndexedInput[]>()
  let minLength = Number.POSITIVE_INFINITY
  let id = 0
  for (const text of unique) {
    if (text.length < minLength) minLength = text.length
    const hash = hashPrefix(text)
    const slot = bitSlot(hash)
    const word = slot >>> 5
    bitset[word] = (bitset[word] ?? 0) | (1 << (slot & 31))
    const entry: IndexedInput = { id, text }
    const bucket = buckets.get(hash)
    if (bucket === undefined) buckets.set(hash, [entry])
    else bucket.push(entry)
    id++
  }

  const seen = new Uint32Array(total)
  let stamp = 0

  return (texts) => {
    if (texts.length === 0) return 0
    if (stamp === 0xffffffff) {
      seen.fill(0)
      stamp = 1
    } else {
      stamp++
    }
    const mark = stamp
    let found = 0
    for (const raw of texts) {
      for (const candidate of decodedTexts(raw)) {
        const haystack = normalize(candidate)
        if (haystack.length < minLength) continue
        const limit = haystack.length - minLength
        let hash = hashPrefix(haystack)
        for (let pos = 0; pos <= limit; pos++) {
          const slot = bitSlot(hash)
          if (((bitset[slot >>> 5] ?? 0) & (1 << (slot & 31))) !== 0) {
            const bucket = buckets.get(hash)
            if (bucket !== undefined) {
              for (const entry of bucket) {
                if (seen[entry.id] !== mark && haystack.startsWith(entry.text, pos)) {
                  seen[entry.id] = mark
                  found++
                  if (found === total) return found
                }
              }
            }
          }
          if (pos < limit) {
            hash =
              (Math.imul((hash - Math.imul(haystack.charCodeAt(pos), HASH_BASE_POW7)) | 0, HASH_BASE) +
                haystack.charCodeAt(pos + SCAN_MIN_LENGTH)) |
              0
          }
        }
      }
    }
    return found
  }
}

async function logRead(
  ctx: CommandContext,
  project: Pick<Project, 'dir'>,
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

/** Appended to a test file's path for its sealed copy (SPEC.md section 7, Level 3). */
export const SEALED_SUFFIX = '.enc'

/** The first bytes of every sealed file. */
const SEALED_MAGIC = new TextEncoder().encode('GPUESEAL')
const NONCE_BYTES = 12
const TAG_BYTES = 16
/** A key is 32 bytes, written as 64 hex characters. */
export const KEY_BYTES = 32

/** The plaintext and the sealed test files the test set `pattern` names, listed without opening any. */
export async function listTestFiles(
  project: Pick<Project, 'dir'>,
  pattern: string,
): Promise<{ readonly plain: string[]; readonly sealed: string[] }> {
  const plain = (await listSetFiles(project, pattern)).filter((file) => !file.endsWith(SEALED_SUFFIX))
  return { plain, sealed: await listSetFiles(project, `${pattern}${SEALED_SUFFIX}`) }
}

/**
 * Encrypts a test file with AES-256-GCM: `GPUESEAL`, a random 12-byte nonce, the ciphertext and the 16-byte tag. The
 * plaintext file's path is the additional authenticated data, so the sealed file decrypts only under that path.
 */
export function sealBytes(key: Uint8Array, path: string, plaintext: Uint8Array): Uint8Array {
  const nonce = randomBytes(NONCE_BYTES)
  const cipher = createCipheriv('aes-256-gcm', key, nonce, { authTagLength: TAG_BYTES })
  cipher.setAAD(new TextEncoder().encode(path))
  const body = Buffer.concat([cipher.update(plaintext), cipher.final()])
  return Buffer.concat([SEALED_MAGIC, nonce, body, cipher.getAuthTag()])
}

/**
 * Decrypts what `sealBytes` wrote for `path`, or `undefined` when the key, the path or the bytes do not authenticate.
 * Never throws with the bytes in a message.
 */
export function openSealedBytes(key: Uint8Array, path: string, sealed: Uint8Array): Uint8Array | undefined {
  const head = SEALED_MAGIC.length
  if (key.length !== KEY_BYTES || sealed.length < head + NONCE_BYTES + TAG_BYTES) return undefined
  if (!SEALED_MAGIC.every((byte, index) => sealed[index] === byte)) return undefined
  try {
    const decipher = createDecipheriv('aes-256-gcm', key, sealed.subarray(head, head + NONCE_BYTES), {
      authTagLength: TAG_BYTES,
    })
    decipher.setAAD(new TextEncoder().encode(path))
    decipher.setAuthTag(sealed.subarray(sealed.length - TAG_BYTES))
    return Buffer.concat([
      decipher.update(sealed.subarray(head + NONCE_BYTES, sealed.length - TAG_BYTES)),
      decipher.final(),
    ])
  } catch {
    return undefined
  }
}

/** A sealed file's lock entry: the SHA-256 of its bytes, the row count and the plaintext SHA-256 it replaced. */
export interface SealedEntry {
  readonly sha256: string
  readonly examples: number
  readonly plaintext: string
}

/**
 * Level 3: writes a sealed copy (`<file>.enc`) of each test file `locked` names, after checking its SHA-256 against
 * the lock, and returns the lock entries of the sealed files. Decodes no row; logs one `digest` line. The plaintext
 * files stay until `removePlaintext`.
 */
export async function sealTestFiles(
  ctx: CommandContext,
  project: Project,
  key: Uint8Array,
  locked: Readonly<Record<string, { readonly sha256: string; readonly examples: number }>>,
): Promise<Record<string, SealedEntry>> {
  const files = Object.keys(locked).toSorted()
  const sealed: Record<string, SealedEntry> = {}
  let touched = 0
  let outcome: ReadsRow['outcome'] = 'failed'
  try {
    for (const file of files) {
      const bytes = await testFiles.read(project, file)
      const hash = sha256(bytes)
      const entry = locked[file]
      if (entry === undefined || hash !== entry.sha256) {
        throw engineError(
          'DATA_HASH_CHANGED',
          `${file} does not match the SHA-256 in data.lock.json; nothing was sealed`,
          {
            file,
          },
        )
      }
      touched += rowLines(decoder.decode(bytes)).length
      const target = `${file}${SEALED_SUFFIX}`
      const cipher = sealBytes(key, file, bytes)
      await writeDataFile(project, target, cipher, 'create')
      sealed[target] = { sha256: sha256(cipher), examples: entry.examples, plaintext: hash }
    }
    outcome = 'ok'
  } finally {
    await logRead(ctx, project, { kind: 'digest', files, examples: touched, outcome })
  }
  return sealed
}

/** Deletes plaintext test files once their sealed copies are written and recorded. */
export async function removePlaintext(project: Pick<Project, 'dir'>, files: readonly string[]): Promise<void> {
  for (const file of files) await testFiles.remove(project, file)
}

/**
 * Digest of the test set for any command. Opens the files inside the guard and logs a `digest` line. Calls no
 * function the package supplies: every fingerprint comes from a declared row field (SPEC.md section 7). Sealed files
 * are hashed as stored and never decrypted, so a digest needs no key (section 7, Level 3).
 */
export async function digestSealed(ctx: CommandContext, project: Project): Promise<SealedDigest> {
  const { plain, sealed } = await listTestFiles(project, project.evaluation.sets.test.path)
  const files = [...plain, ...sealed].toSorted()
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
      if (sealed.includes(file)) continue
      const rows = rowLines(decoder.decode(bytes))
      examples[file] = rows.length
      let unparsed = 0
      for (const { text } of rows) {
        touched++
        const example = parseRow(text)
        if (example === undefined) {
          unparsed++
          continue
        }
        inputs.add(fingerprint(inputText(example.input)))
        if (example.group !== undefined) groups.add(fingerprint(example.group))
        for (const word of example.vocab ?? []) words.add(fingerprint(word))
      }
      invalid[file] = unparsed
    }
    outcome = 'ok'
  } finally {
    await logRead(ctx, project, { kind: 'digest', files, examples: touched, outcome })
  }
  return {
    files: hashes,
    sealed,
    examples,
    invalid,
    fingerprints: { inputs: sorted(inputs), groups: sorted(groups), vocabulary: sorted(words) },
  }
}

/** The plaintext of a test file, decrypted in memory when it is sealed. */
async function testText(project: Pick<Project, 'dir'>, file: string, key: Uint8Array | undefined): Promise<string> {
  return plaintextOf(file, await testFiles.read(project, file), key)
}

/** The plaintext of a test file's bytes, decrypted in memory when it is sealed. */
function plaintextOf(file: string, bytes: Uint8Array, key: Uint8Array | undefined): string {
  if (!file.endsWith(SEALED_SUFFIX)) return decoder.decode(bytes)
  if (key === undefined) throw engineError('SEAL_KEY_MISSING', `${file} is sealed and no key was given`, { file })
  const opened = openSealedBytes(key, file.slice(0, -SEALED_SUFFIX.length), bytes)
  if (opened === undefined) throw engineError('SEAL_KEY_INVALID', `the key does not decrypt ${file}`, { file })
  return decoder.decode(opened)
}

/**
 * Reads the test set: examples per named set (one file is one set, named after the file). Throws `DATA_TEST_READ`
 * unless the command is `promote` without `--verify`, `--seal` or `--scan`. Every read appends an `examples` line to `reads.jsonl`. When
 * the set is sealed, it reads the sealed files only and decrypts them in memory with `key` (SPEC.md section 7, Level 3).
 */
export async function readSealed(
  ctx: CommandContext,
  project: Project,
  key?: Uint8Array,
): Promise<Record<string, Example[]>> {
  const mode = ['verify', 'seal', 'scan'].find((flag) => ctx.flags[flag] === true)
  if (ctx.command !== 'promote' || mode !== undefined) {
    const command = ctx.command === 'promote' ? `promote --${mode}` : ctx.command
    throw engineError('DATA_TEST_READ', `\`${command}\` asked to read the test set; only \`promote\` reads it`)
  }
  const { plain, sealed } = await listTestFiles(project, project.evaluation.sets.test.path)
  const files = sealed.length > 0 ? sealed : plain
  const sets: Record<string, Example[]> = Object.create(null)
  let decoded = 0
  let outcome: ReadsRow['outcome'] = 'failed'
  try {
    for (const file of files) {
      const name = file.endsWith(SEALED_SUFFIX) ? file.slice(0, -SEALED_SUFFIX.length) : file
      const rows = parseRows(name, await testText(project, file, key))
      sets[basename(name, extname(name))] = rows
      decoded += rows.length
    }
    outcome = 'ok'
  } finally {
    await logRead(ctx, project, { kind: 'examples', files, examples: decoded, outcome })
  }
  return sets
}

/**
 * `promote --scan`: opens each test file `locked` names inside the guard, checks it against its locked SHA-256,
 * decrypts a sealed one in memory with `key`, and returns a scan that answers counts only. Calls no function the
 * package supplies and logs one `digest` row (SPEC.md section 6, Promote).
 */
export async function scanTestInputs(
  ctx: CommandContext,
  project: Pick<Project, 'dir'>,
  locked: Readonly<Record<string, { readonly sha256: string }>>,
  key: Uint8Array | undefined,
): Promise<TestInputScan> {
  if (ctx.command !== 'promote' || ctx.flags.scan !== true) {
    throw engineError(
      'DATA_TEST_READ',
      `\`${ctx.command}\` asked to scan for test inputs; only \`promote --scan\` does`,
    )
  }
  const files = Object.keys(locked).toSorted()
  const sets: Record<string, Example[]> = {}
  let touched = 0
  let outcome: ReadsRow['outcome'] = 'failed'
  try {
    for (const file of files) {
      let bytes: Uint8Array
      try {
        bytes = await testFiles.read(project, file)
      } catch {
        throw engineError('DATA_HASH_CHANGED', `${file} is in data.lock.json but cannot be read`, { file })
      }
      if (sha256(bytes) !== locked[file]?.sha256) {
        throw engineError('DATA_HASH_CHANGED', `${file} does not match the SHA-256 in data.lock.json`, { file })
      }
      const text = plaintextOf(file, bytes, key)
      const name = file.endsWith(SEALED_SUFFIX) ? file.slice(0, -SEALED_SUFFIX.length) : file
      const rows = parseRows(name, text)
      sets[name] = rows
      touched += rows.length
    }
    outcome = 'ok'
  } finally {
    await logRead(ctx, project, { kind: 'digest', files, examples: touched, outcome })
  }
  return testInputScanner(sets)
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
