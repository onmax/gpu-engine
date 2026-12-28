// Datasets, the lock and the section 7 data checks. Owner: H2. SPEC.md sections 6 (Datasets) and 7.
// Train and dev files open through io.ts. The test set is only digested by the guard (sealed.ts), never read: its
// counts and fingerprints come from the digest, or from data.lock.json when every test file matches its hash.
// A retrieve head's table (`eval.table`) is an input, not a split: it is read, checked and hashed in the lock under
// `table`, and train and dev gold ids are checked against it (RH1).

import { basename, dirname, extname } from 'node:path'
import * as v from 'valibot'
import { diagnostic, GpuEngineError } from '../errors.ts'
import { featurize } from '../kit/featurize.ts'
import { createRandom } from '../kit/rng.ts'
import { countTokens } from '../kit/tokenize.ts'
import type {
  CommandContext,
  DatasetGenerator,
  Diagnostic,
  Example,
  ModelDefinition,
  Project,
  SetKind,
  TableRow,
} from '../types.ts'
import {
  hasAnyFile,
  isMissingFile,
  listSetFiles,
  parseRow,
  readDataBytes,
  readDataFile,
  rowLines,
  sha256,
  writeDataFile,
} from './io.ts'
import { nonNegativeInteger, object, readJson, record, sha256Hex, strictObject } from './json.ts'
import { digestSealed, fingerprint, inputText } from './sealed.ts'
import type { SealedDigest } from './sealed.ts'

/** The lock file, relative to the package. */
export const LOCK_FILE = 'data.lock.json'

/** The three sets in lock and seed order. */
export const SET_KINDS: readonly SetKind[] = ['train', 'dev', 'test']

/** Added to the dataset seed once per set index, so train, dev and test draw different streams. */
const SEED_STEP = 2_654_435_769

/** Sorted, distinct fingerprints of input texts, group names and `vocab` words. */
export type Fingerprints = SealedDigest['fingerprints']

export interface LockedFile {
  readonly sha256: string
  /** Non-empty rows. */
  readonly examples: number
  /** A sealed test file's: the SHA-256 of the plaintext file it replaced (SPEC.md section 7, Level 3). */
  readonly plaintext?: string
}

export interface LockedSet {
  readonly files: Readonly<Record<string, LockedFile>>
  /** The test set's fingerprints. Train and dev fingerprints are computed from their files on every run. */
  readonly fingerprints?: Fingerprints
}

/** An entry of the lock: one of the three sets, or a retrieve head's table. */
export type LockKind = SetKind | 'table'

/** `data.lock.json`: per set, and for a retrieve head per table, the files it was recorded with. */
export type DataLock = { readonly [K in LockKind]?: LockedSet }

export type FingerprintKind = keyof Fingerprints

/** What the checks know about one set: hashes, row counts and fingerprints, never text. */
export interface SetFacts {
  readonly kind: SetKind
  readonly pattern: string
  readonly files: Readonly<Record<string, LockedFile>>
  /** Per kind of value, each fingerprint and the files that hold it. */
  readonly fingerprints: { readonly [K in FingerprintKind]: ReadonlyMap<string, readonly string[]> }
}

export type DataFacts = { readonly [K in SetKind]: SetFacts }

/** The decoded train and dev examples per named set (one file is one set, named after the file). */
export type SetExamples = Readonly<Record<string, readonly Example[]>>

/** A retrieve head's table file as the checks see it. */
export interface TableFacts {
  readonly files: Readonly<Record<string, LockedFile>>
  /** The ids of the rows that parse, or `undefined` when there is no table to check gold against. */
  readonly ids?: ReadonlySet<string>
  /** The rows that parse. */
  readonly rows: readonly TableRow[]
  readonly diagnostics: readonly Diagnostic[]
}

export interface DataStep {
  readonly diagnostics: readonly Diagnostic[]
  /** The lock after the step, with any entry it recorded. */
  readonly lock: DataLock
  /** Files the generators wrote. */
  readonly written: readonly string[]
  readonly examples: { readonly train: SetExamples; readonly dev: SetExamples }
}

/** The pattern of a set, such as `data/dev/*.jsonl`. */
export function setPattern(project: Pick<Project, 'evaluation'>, kind: SetKind): string {
  const { sets } = project.evaluation
  return kind === 'test' ? sets.test.path : sets[kind]
}

/** The seed of a set's generator: `(seed + j * 2654435769) mod 2^32`, `j` its index in train, dev, test. */
export function setSeed(seed: number, kind: SetKind): number {
  return (seed + SET_KINDS.indexOf(kind) * SEED_STEP) >>> 0
}

/** The file a generator writes: the set pattern with `*` read as `main` and `?` as `0`. */
export function generatedFile(pattern: string): string {
  return `${dirname(pattern)}/${basename(pattern).replaceAll('*', 'main').replaceAll('?', '0')}`
}

/**
 * Runs the generator, when there is one, of each set whose folder holds no file and writes its rows, one JSON object per line. A folder
 * with any file is left alone, and the write fails rather than replace a file. Returns the files written.
 */
export async function generateData(project: Project): Promise<string[]> {
  const { generate } = project.evaluation.data
  if (generate === undefined) return []
  const written: string[] = []
  for (const kind of SET_KINDS) {
    const generator = generate[kind]
    const pattern = setPattern(project, kind)
    if (generator === undefined || (await hasAnyFile(project, dirname(pattern)))) continue
    const file = generatedFile(pattern)
    await writeDataFile(project, file, generatedText(project, kind, generator), 'create')
    written.push(file)
  }
  return written
}

/** What a set's generator writes: one `JSON.stringify(example)` per line, seeded for the set. */
function generatedText(project: Project, kind: SetKind, generator: DatasetGenerator): string {
  const examples = generator(createRandom(setSeed(project.evaluation.data.seed, kind)))
  return examples.map((example) => `${JSON.stringify(example)}\n`).join('')
}

/** The sets `loop --regenerate` may rewrite. The test set is written once and never again. */
export const REGENERATE_KINDS = ['train', 'dev'] as const

export type RegenerateKind = (typeof REGENERATE_KINDS)[number]

/**
 * `DATA_GENERATOR_CHANGED`: a train or dev generated file that is not what its generator writes now. Runs the train
 * and dev generators in memory; never the test generator. A set whose generated file does not exist is not compared.
 */
export async function checkGenerators(project: Project): Promise<Diagnostic[]> {
  const { generate } = project.evaluation.data
  const found: Diagnostic[] = []
  for (const kind of REGENERATE_KINDS) {
    const generator = generate?.[kind]
    if (generator === undefined) continue
    const file = generatedFile(setPattern(project, kind))
    let bytes: Uint8Array
    try {
      bytes = await readDataBytes(project, file)
    } catch (error) {
      if (isMissingFile(error)) continue
      throw error
    }
    const now = generatedText(project, kind, generator)
    const before = new TextDecoder().decode(bytes)
    if (now === before) continue
    const counts = `${rowLines(now).length} rows now, ${rowLines(before).length} in the file`
    const message = `${file} is not what the ${kind} generator writes now (${counts})`
    found.push(diagnostic('DATA_GENERATOR_CHANGED', message, { file }))
  }
  return found
}

/**
 * `loop --regenerate`: rewrites the generated file of each set in `kinds` from its generator and deletes the set's
 * entry from `data.lock.json`, so the next data step records it again. Leaves the lock alone when it does not parse
 * (the data step reports that). Returns the files written. The caller checks that each set has a generator.
 */
export async function regenerateData(project: Project, kinds: readonly RegenerateKind[]): Promise<string[]> {
  const written: string[] = []
  for (const kind of kinds) {
    const generator = project.evaluation.data.generate?.[kind]
    if (generator === undefined) continue
    const file = generatedFile(setPattern(project, kind))
    await writeDataFile(project, file, generatedText(project, kind, generator), 'replace')
    written.push(file)
  }
  const { lock, problem } = await readLock(project)
  if (problem === undefined && kinds.some((kind) => lock[kind] !== undefined)) {
    const kept: DataLock = Object.fromEntries(Object.entries(lock).filter(([kind]) => !kinds.some((k) => k === kind)))
    await writeDataFile(project, LOCK_FILE, lockText(kept), 'replace')
  }
  return written
}

function plural(count: number, noun: string, verb?: readonly [string, string]): string {
  const words = `${count} ${count === 1 ? noun : `${noun}s`}`
  return verb === undefined ? words : `${words} ${count === 1 ? verb[0] : verb[1]}`
}

/**
 * Why a retrieve gold does not fit: not an array of at least one id without repeats, or an id outside the table's
 * `ids` (unchecked when there is no table).
 */
function retrieveGoldProblem(
  gold: Example['gold'],
  ids: ReadonlySet<string> | undefined,
): 'invalid' | 'unknown' | undefined {
  if (typeof gold === 'string' || gold.length === 0) return 'invalid'
  const values: readonly unknown[] = gold
  if (!values.every((id) => typeof id === 'string') || new Set(values).size !== values.length) return 'invalid'
  return ids === undefined || values.every((id) => typeof id === 'string' && ids.has(id)) ? undefined : 'unknown'
}

/**
 * Checks decoded rows against one head, reusing its label set. `ids` are a retrieve head's table ids. The data
 * step checks train and dev with it, and `promote` the test rows it reads.
 */
export function goldChecker(
  model: ModelDefinition,
  ids: ReadonlySet<string> | undefined,
): (example: Example) => 'invalid' | 'unknown' | undefined {
  const known = new Set<string>('labels' in model.head ? model.head.labels : [])
  return (example) => goldProblem(model, example, ids, known)
}

function goldProblem(
  model: ModelDefinition,
  example: Example,
  ids: ReadonlySet<string> | undefined,
  known: ReadonlySet<string>,
): 'invalid' | 'unknown' | undefined {
  const { head } = model
  const { gold } = example
  if (typeof example.input !== 'string') {
    try {
      featurize(model.input, example.input)
    } catch {
      return 'invalid'
    }
  }
  if (head.kind === 'retrieve') return retrieveGoldProblem(gold, ids)
  if ('outputs' in head) {
    if (typeof gold === 'string') return 'invalid'
    const values: readonly unknown[] = gold
    return values.length === head.outputs && values.every((value) => Number.isFinite(value)) ? undefined : 'invalid'
  }
  if (head.kind === 'pooled') {
    if (typeof gold !== 'string') return 'invalid'
    return known.has(gold) ? undefined : 'unknown'
  }
  if (typeof gold === 'string') return 'invalid'
  const labels: readonly unknown[] = gold
  if (labels.length !== countTokens(inputText(example.input))) return 'invalid'
  if (!labels.every((label) => typeof label === 'string')) return 'invalid'
  return labels.every((label) => typeof label === 'string' && known.has(label)) ? undefined : 'unknown'
}

type FingerprintMaps = { readonly [K in FingerprintKind]: Map<string, string[]> }

/** Adds the fingerprint of `text`, held by `file`, to `map`. */
function addFingerprint(map: Map<string, string[]>, text: string, file: string): void {
  const key = fingerprint(text)
  const files = map.get(key)
  if (files === undefined) map.set(key, [file])
  else if (!files.includes(file)) files.push(file)
}

interface ReadSet {
  readonly facts: SetFacts
  readonly examples: SetExamples
  readonly diagnostics: readonly Diagnostic[]
}

const rowProblems = {
  DATA_ROW_INVALID: { verb: ['is', 'are'], what: 'not a JSON { input, gold } row with gold in the shape of the head' },
  DATA_LABEL_UNKNOWN: { verb: ['has', 'have'], what: 'a gold label outside the head labels' },
  TABLE_ROW_INVALID: {
    verb: ['is', 'are'],
    what: 'not a JSON { id, text } row with a non-empty string id no earlier row uses',
  },
  TABLE_ID_UNKNOWN: { verb: ['has', 'have'], what: 'a gold id that names no row of the table' },
} as const

const rowCodes = {
  DATA_ROW_INVALID: 'DATA_ROW_INVALID',
  DATA_LABEL_UNKNOWN: 'DATA_LABEL_UNKNOWN',
  TABLE_ROW_INVALID: 'DATA_ROW_INVALID',
  TABLE_ID_UNKNOWN: 'DATA_LABEL_UNKNOWN',
} as const

function rowDiagnostic(problem: keyof typeof rowProblems, file: string, lines: readonly number[]): Diagnostic {
  const [first] = lines
  const code = rowCodes[problem]
  const { verb, what } = rowProblems[problem]
  const message = `${file}: ${plural(lines.length, 'row', verb)} ${what} (first at line ${first})`
  return diagnostic(code, message, { file, line: first })
}

/** The rows of a table file that parse, and the lines that do not (or repeat an earlier id). */
export function parseTable(text: string): { readonly rows: TableRow[]; readonly invalid: number[] } {
  const rows: TableRow[] = []
  const invalid: number[] = []
  const seen = new Set<string>()
  for (const { line, text: row } of rowLines(text)) {
    let value: unknown
    try {
      value = JSON.parse(row)
    } catch {
      invalid.push(line)
      continue
    }
    const id: unknown = typeof value === 'object' && value !== null && 'id' in value ? value.id : undefined
    const label: unknown = typeof value === 'object' && value !== null && 'text' in value ? value.text : undefined
    if (typeof id !== 'string' || id === '' || typeof label !== 'string' || seen.has(id)) {
      invalid.push(line)
      continue
    }
    seen.add(id)
    rows.push({ id, text: label })
  }
  return { rows, invalid }
}

/**
 * A retrieve head's table: the rows of `eval.table` that parse, or `undefined` for another head or when the file does
 * not exist. `loadProject` calls it; the data step reports what is wrong with the file.
 */
export async function readTable(
  model: ModelDefinition,
  evaluation: Project['evaluation'],
  dir: string,
): Promise<TableRow[] | undefined> {
  if (model.head.kind !== 'retrieve' || evaluation.table === undefined) return undefined
  try {
    return parseTable(await readDataFile({ dir }, evaluation.table)).rows
  } catch (error) {
    if (isMissingFile(error)) return undefined
    throw error
  }
}

/** Reads and checks a retrieve head's table file: `DATA_SET_MISSING` without one, `DATA_ROW_INVALID` for bad rows. */
async function readTableFacts(project: Project): Promise<TableFacts | undefined> {
  if (project.model.head.kind !== 'retrieve') return undefined
  const file = project.evaluation.table
  if (file === undefined) {
    const message = 'a retrieve head needs eval.table, a JSONL file of { id, text } rows, and the eval has none'
    return { files: {}, rows: [], diagnostics: [diagnostic('DATA_SET_MISSING', message)] }
  }
  let bytes: Uint8Array
  try {
    bytes = await readDataBytes(project, file)
  } catch (error) {
    if (!isMissingFile(error)) throw error
    const message = `0 files match ${file}, so the retrieve head has no table`
    return { files: {}, rows: [], diagnostics: [diagnostic('DATA_SET_MISSING', message, { file })] }
  }
  const { rows, invalid } = parseTable(new TextDecoder().decode(bytes))
  const diagnostics: Diagnostic[] = []
  if (invalid.length > 0) diagnostics.push(rowDiagnostic('TABLE_ROW_INVALID', file, invalid))
  if (rows.length === 0 && invalid.length === 0) {
    diagnostics.push(diagnostic('DATA_SET_MISSING', `${file} has 0 rows, so the retrieve head has no table`, { file }))
  }
  return {
    files: { [file]: { sha256: sha256(bytes), examples: rows.length + invalid.length } },
    ids: new Set(rows.map((row) => row.id)),
    rows,
    diagnostics,
  }
}

/**
 * A retrieve head's table rows for a command that runs the model without a data step (`inspect`), checked by the
 * data step's rules: `DATA_SET_MISSING` or `DATA_ROW_INVALID` is thrown. `undefined` for another head.
 */
export async function readTableRows(project: Project): Promise<readonly TableRow[] | undefined> {
  const facts = await readTableFacts(project)
  const [problem] = facts?.diagnostics ?? []
  if (problem !== undefined) throw new GpuEngineError(problem)
  return facts?.rows
}

/** Reads and checks the rows of the train or dev set; a retrieve head's gold ids against the table's `ids`. */
async function readSet(project: Project, kind: 'train' | 'dev', ids?: ReadonlySet<string>): Promise<ReadSet> {
  const pattern = setPattern(project, kind)
  const checkGold = goldChecker(project.model, ids)
  const found: FingerprintMaps = { inputs: new Map(), groups: new Map(), vocabulary: new Map() }
  const files: Record<string, LockedFile> = {}
  const examples: Record<string, Example[]> = Object.create(null)
  const diagnostics: Diagnostic[] = []
  for (const file of await listSetFiles(project, pattern)) {
    const bytes = await readDataBytes(project, file)
    const rows = rowLines(new TextDecoder().decode(bytes))
    files[file] = { sha256: sha256(bytes), examples: rows.length }
    const decoded: Example[] = []
    const invalid: number[] = []
    const unknown: number[] = []
    const rawInputs = new Set<string>()
    const rawGroups = new Set<string>()
    const rawVocab = new Set<string>()
    for (const { line, text } of rows) {
      const example = parseRow(text)
      const problem = example === undefined ? 'invalid' : checkGold(example)
      if (problem === 'invalid' || example === undefined) {
        invalid.push(line)
        continue
      }
      if (problem === 'unknown') unknown.push(line)
      else decoded.push(example)
      rawInputs.add(inputText(example.input))
      if (example.group !== undefined) rawGroups.add(example.group)
      if (example.vocab !== undefined) {
        for (const word of example.vocab) rawVocab.add(word)
      }
    }
    for (const text of rawInputs) addFingerprint(found.inputs, text, file)
    for (const group of rawGroups) addFingerprint(found.groups, group, file)
    for (const word of rawVocab) addFingerprint(found.vocabulary, word, file)
    if (invalid.length > 0) diagnostics.push(rowDiagnostic('DATA_ROW_INVALID', file, invalid))
    if (unknown.length > 0) {
      const problem = project.model.head.kind === 'retrieve' ? 'TABLE_ID_UNKNOWN' : 'DATA_LABEL_UNKNOWN'
      diagnostics.push(rowDiagnostic(problem, file, unknown))
    }
    examples[basename(file, extname(file))] = decoded
  }
  return { facts: { kind, pattern, files, fingerprints: found }, examples, diagnostics }
}

/** Whether `current` has exactly the recorded files with the recorded hashes. */
function matchesLock(entry: LockedSet, current: Readonly<Record<string, LockedFile>>): boolean {
  const recorded = Object.keys(entry.files)
  if (recorded.length !== Object.keys(current).length) return false
  return recorded.every((file) => current[file]?.sha256 === entry.files[file]?.sha256)
}

interface TestSet {
  readonly facts: SetFacts
  readonly diagnostics: readonly Diagnostic[]
  /** The fingerprints to record when the lock has no test entry. */
  readonly fingerprints: Fingerprints
}

/**
 * The test set's facts from its digest. When every test file matches the lock, the lock's fingerprints stand in for
 * the digest's and rows the digest could not decode are not reported (SPEC.md section 6, Datasets). Sealed files
 * take their row counts from the lock, and sealed files without a test entry are `SEAL_LOCK_INVALID` (section 7).
 */
export function testFacts(pattern: string, digest: SealedDigest, entry: LockedSet | undefined): TestSet {
  const files: Record<string, LockedFile> = {}
  for (const [file, hash] of Object.entries(digest.files)) {
    const examples = digest.sealed.includes(file) ? entry?.files[file]?.examples : digest.examples[file]
    files[file] = { sha256: hash, examples: examples ?? 0 }
  }
  const locked = entry?.fingerprints !== undefined && matchesLock(entry, files) ? entry.fingerprints : undefined
  const source = locked ?? digest.fingerprints
  const names = Object.keys(files).toSorted()
  const spread = (values: readonly string[]) => new Map(values.map((value) => [value, names]))
  const diagnostics: Diagnostic[] = []
  if (entry === undefined && digest.sealed.length > 0) {
    const message = `${digest.sealed.join(', ')} ${digest.sealed.length === 1 ? 'is' : 'are'} sealed, and ${LOCK_FILE} has no test entry with their fingerprints`
    diagnostics.push(diagnostic('SEAL_LOCK_INVALID', message, { file: LOCK_FILE }))
  }
  if (locked === undefined) {
    for (const file of names) {
      const invalid = digest.invalid[file] ?? 0
      if (invalid === 0) continue
      const message = `${file}: ${plural(invalid, 'row', ['is', 'are'])} not a JSON { input, gold } row (counted by the guard's digest)`
      diagnostics.push(diagnostic('DATA_ROW_INVALID', message, { file }))
    }
  }
  const fingerprints = {
    inputs: spread(source.inputs),
    groups: spread(source.groups),
    vocabulary: spread(source.vocabulary),
  }
  return { facts: { kind: 'test', pattern, files, fingerprints }, diagnostics, fingerprints: digest.fingerprints }
}

/** `DATA_SET_MISSING`: a set whose pattern matches no file. */
export function checkSetsExist(facts: DataFacts): Diagnostic[] {
  const found: Diagnostic[] = []
  for (const kind of SET_KINDS) {
    if (Object.keys(facts[kind].files).length > 0) continue
    found.push(diagnostic('DATA_SET_MISSING', `0 files match ${facts[kind].pattern}, so the ${kind} set is missing`))
  }
  return found
}

/** `DATA_SET_TOO_SMALL`: a file with fewer rows than `minSize` asks for its set. */
export function checkSizes(facts: DataFacts, minSize: Readonly<Record<SetKind, number>>): Diagnostic[] {
  const found: Diagnostic[] = []
  for (const kind of SET_KINDS) {
    for (const [file, { examples }] of Object.entries(facts[kind].files)) {
      if (examples >= minSize[kind]) continue
      const message = `${file} has ${plural(examples, 'example')}; minSize.${kind} is ${minSize[kind]}`
      found.push(diagnostic('DATA_SET_TOO_SMALL', message, { file }))
    }
  }
  return found
}

function sharedCheck(kind: FingerprintKind) {
  if (kind === 'inputs') return { code: 'DATA_SPLIT_OVERLAP', noun: 'example' } as const
  if (kind === 'groups') return { code: 'DATA_GROUP_SHARED', noun: 'group' } as const
  return { code: 'DATA_VOCAB_SHARED', noun: 'vocabulary word' } as const
}

const pairs: readonly (readonly [SetKind, SetKind])[] = [
  ['train', 'dev'],
  ['train', 'test'],
  ['dev', 'test'],
]

/**
 * `DATA_SPLIT_OVERLAP`, `DATA_GROUP_SHARED` or `DATA_VOCAB_SHARED`: fingerprints held by two sets. Counts distinct
 * shared values and names the files of both sets that hold them.
 */
export function checkShared(facts: DataFacts, kind: FingerprintKind): Diagnostic[] {
  const { code, noun } = sharedCheck(kind)
  const found: Diagnostic[] = []
  for (const [a, b] of pairs) {
    const left = facts[a].fingerprints[kind]
    const right = facts[b].fingerprints[kind]
    const [smaller, larger] = left.size <= right.size ? [left, right] : [right, left]
    const shared: string[] = []
    for (const key of smaller.keys()) {
      if (larger.has(key)) shared.push(key)
    }
    if (shared.length === 0) continue
    const filesOf = (map: ReadonlyMap<string, readonly string[]>) =>
      [...new Set(shared.flatMap((key) => map.get(key) ?? []))].toSorted().join(', ')
    const subject = plural(shared.length, noun, ['appears', 'appear'])
    found.push(diagnostic(code, `${subject} in both ${a} (${filesOf(left)}) and ${b} (${filesOf(right)})`))
  }
  return found
}

/** `DATA_HASH_CHANGED`: a recorded set, or the recorded table, whose files differ from its lock entry. */
export function checkLock(
  facts: DataFacts,
  lock: DataLock,
  table?: Readonly<Record<string, LockedFile>>,
): Diagnostic[] {
  const found: Diagnostic[] = []
  const entries: readonly (readonly [LockKind, Readonly<Record<string, LockedFile>>])[] = [
    ...SET_KINDS.map((kind) => [kind, facts[kind].files] as const),
    ...(table === undefined ? [] : [['table', table] as const]),
  ]
  for (const [kind, current] of entries) {
    const entry = lock[kind]
    if (entry === undefined) continue
    for (const file of [...new Set([...Object.keys(entry.files), ...Object.keys(current)])].toSorted()) {
      const recorded = entry.files[file]
      const now = current[file]
      if (recorded !== undefined && now !== undefined && recorded.sha256 === now.sha256) continue
      let message: string
      if (recorded === undefined) message = `${file} is not in the ${kind} entry of ${LOCK_FILE}`
      else if (now === undefined) message = `${file} is in the ${kind} entry of ${LOCK_FILE} but no longer exists`
      else {
        const counts = `${plural(now.examples, 'example')} now, ${recorded.examples} recorded`
        message = `${file} does not match the SHA-256 in ${LOCK_FILE} (${counts})`
      }
      found.push(diagnostic('DATA_HASH_CHANGED', message, { file }))
    }
  }
  return found
}

/** The entries of the lock in written order: the three sets, then a retrieve head's table. */
export const LOCK_KINDS: readonly LockKind[] = [...SET_KINDS, 'table']

const lockedFiles = record(
  object({ sha256: sha256Hex, examples: nonNegativeInteger, plaintext: v.optional(sha256Hex) }),
)

const lockedSet = object({ files: lockedFiles })

const lockSchema: v.GenericSchema<unknown, DataLock> = strictObject({
  train: v.optional(lockedSet),
  dev: v.optional(lockedSet),
  test: v.optional(
    object({
      files: lockedFiles,
      fingerprints: object({
        inputs: v.array(v.string()),
        groups: v.array(v.string()),
        vocabulary: v.array(v.string()),
      }),
    }),
  ),
  table: v.optional(lockedSet),
})

/** Parses `data.lock.json` text, or `undefined` when it is not a lock. */
export function parseLock(text: string): DataLock | undefined {
  const result = readJson(lockSchema, text)
  return result.ok ? result.value : undefined
}

/** The lock as written: sets in train, dev, test order, then the table, files sorted, two-space indent, final newline. */
export function lockText(lock: DataLock): string {
  const ordered: Record<string, unknown> = {}
  for (const kind of LOCK_KINDS) {
    const entry = lock[kind]
    if (entry === undefined) continue
    const files: Record<string, LockedFile> = {}
    for (const file of Object.keys(entry.files).toSorted()) {
      const locked = entry.files[file]
      if (locked === undefined) continue
      const { sha256: hash, examples, plaintext } = locked
      files[file] = plaintext === undefined ? { sha256: hash, examples } : { sha256: hash, examples, plaintext }
    }
    const prints = entry.fingerprints
    ordered[kind] =
      prints === undefined
        ? { files }
        : { files, fingerprints: { inputs: prints.inputs, groups: prints.groups, vocabulary: prints.vocabulary } }
  }
  return `${JSON.stringify(ordered, null, 2)}\n`
}

async function readLock(project: Project): Promise<{ readonly lock: DataLock; readonly problem?: Diagnostic }> {
  let text: string
  try {
    text = await readDataFile(project, LOCK_FILE)
  } catch (error) {
    if (isMissingFile(error)) return { lock: {} }
    throw error
  }
  const lock = parseLock(text)
  if (lock !== undefined) return { lock }
  const message = `${LOCK_FILE} is not a lock file, so no recorded hash can be compared`
  return { lock: {}, problem: diagnostic('DATA_HASH_CHANGED', message, { file: LOCK_FILE }) }
}

interface Inspected {
  readonly diagnostics: readonly Diagnostic[]
  readonly facts: DataFacts
  readonly table?: TableFacts
  readonly lock: DataLock
  readonly testFingerprints: Fingerprints
  readonly examples: DataStep['examples']
}

async function inspectData(ctx: CommandContext, project: Project): Promise<Inspected> {
  const { lock, problem } = await readLock(project)
  const table = await readTableFacts(project)
  const train = await readSet(project, 'train', table?.ids)
  const dev = await readSet(project, 'dev', table?.ids)
  const test = testFacts(setPattern(project, 'test'), await digestSealed(ctx, project), lock.test)
  const facts: DataFacts = { train: train.facts, dev: dev.facts, test: test.facts }
  const diagnostics = [
    ...checkSetsExist(facts),
    ...checkSizes(facts, project.evaluation.data.minSize),
    ...(table?.diagnostics ?? []),
    ...train.diagnostics,
    ...dev.diagnostics,
    ...test.diagnostics,
    ...checkShared(facts, 'inputs'),
    ...checkShared(facts, 'groups'),
    ...checkShared(facts, 'vocabulary'),
    ...(problem === undefined ? checkLock(facts, lock, table?.files) : [problem]),
  ]
  return {
    diagnostics,
    facts,
    ...(table === undefined ? {} : { table }),
    lock,
    testFingerprints: test.fingerprints,
    examples: { train: train.examples, dev: dev.examples },
  }
}

/** The lock with an entry for every set, and a retrieve head's table, it does not record yet. */
export function recordLock(
  lock: DataLock,
  facts: DataFacts,
  testFingerprints: Fingerprints,
  table?: Readonly<Record<string, LockedFile>>,
): DataLock {
  const tableEntry = lock.table ?? (table === undefined ? undefined : { files: table })
  return {
    train: lock.train ?? { files: facts.train.files },
    dev: lock.dev ?? { files: facts.dev.files },
    test: lock.test ?? { files: facts.test.files, fingerprints: testFingerprints },
    ...(tableEntry === undefined ? {} : { table: tableEntry }),
  }
}

/** Diagnostics, lock and decoded train/dev examples from a read-only data check. */
export interface CheckedData {
  readonly diagnostics: readonly Diagnostic[]
  readonly lock: DataLock
  readonly examples: DataStep['examples']
}

/** Runs every data check without writing, returning its diagnostics, lock and decoded train/dev examples. */
export async function inspectDataChecks(ctx: CommandContext, project: Project): Promise<CheckedData> {
  const { diagnostics, lock, examples } = await inspectData(ctx, project)
  return { diagnostics, lock, examples }
}

/** Runs every data check and returns its diagnostics. Names files and counts, never examples. Writes nothing. */
export async function checkData(ctx: CommandContext, project: Project): Promise<Diagnostic[]> {
  return [...(await inspectData(ctx, project)).diagnostics]
}

/**
 * The data step of a command that trains: generate the empty sets, compare the train and dev generated files with
 * their generators, run every check, and when all pass record the sets `data.lock.json` does not hold yet. Returns the diagnostics and the decoded train and dev examples.
 */
export async function runDataStep(ctx: CommandContext, project: Project): Promise<DataStep> {
  const written = await generateData(project)
  const changed = await checkGenerators(project)
  const inspected = await inspectData(ctx, project)
  const diagnostics = [...changed, ...inspected.diagnostics]
  let { lock } = inspected
  const tableFiles = inspected.table?.files
  const missing = SET_KINDS.some((kind) => lock[kind] === undefined) || (tableFiles !== undefined && !lock.table)
  if (diagnostics.length === 0 && missing) {
    lock = recordLock(lock, inspected.facts, inspected.testFingerprints, tableFiles)
    await writeDataFile(project, LOCK_FILE, lockText(lock), 'replace')
  }
  return { diagnostics, lock, written, examples: inspected.examples }
}
