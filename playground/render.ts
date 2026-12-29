// The playground runner: `render(files)` runs an example from examples/<id>/ on the CPU and returns its output as HTML.
// Pure and browser-safe: it imports only the `gpu-engine` root entry, reads nothing but `files`, and never throws.
//
// `files` maps a path inside the example folder to its content. It needs `example.json`, which names the other files:
//   { "title", "model": "<id>.model.ts", "input": "input.txt", "weights": "weights.bin", "table"?: "table.jsonl",
//     "trained": "<modelFingerprint of the model file the weights were trained from>" }
// Each non-empty line of the input file is one input. The weights are bytes. A retrieve model also needs its table.
// The model file is not run: the weights carry the definition. When its fingerprint differs from `trained`, the reader
// changed the model, and the result is an issue that says the model needs training.

import { loadModel, tokenize } from 'gpu-engine'
import type { Head, Model, RetrieveMatch, TableRow, Token } from 'gpu-engine'

export type Files = Readonly<Record<string, string | Uint8Array>>

export interface Issue {
  readonly file?: string
  readonly line?: number
  readonly message: string
}

export interface Rendered {
  readonly html: string
  readonly issues?: readonly Issue[]
}

/** What `example.json` holds. `pnpm examples` writes it next to the weights. */
export interface ExampleManifest {
  readonly title: string
  readonly model: string
  readonly input: string
  readonly weights: string
  readonly table?: string
  readonly trained: string
}

export const MANIFEST = 'example.json'

/** Matches in a ranking the playground shows per query. */
const TOP = 3

const EMPTY_MAP: ReadonlyMap<string, string> = new Map()

interface CachedModel {
  readonly weights: Uint8Array
  readonly tableFile: string | undefined
  readonly tableText: string | undefined
  readonly tableById: ReadonlyMap<string, string>
  readonly tableIssues: readonly Issue[]
  readonly model: Model
  inUse: number
  evicted: boolean
}

let cachedFingerprint: { readonly source: string; readonly value: string } | undefined
let cachedModel: CachedModel | undefined

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false
  }
  return true
}

async function releaseModel(entry: CachedModel): Promise<void> {
  entry.inUse--
  if (entry.evicted && entry.inUse === 0) await entry.model.destroy()
}

function fingerprintText(source: string): string {
  const tokens: string[] = []
  const lex =
    /\s+|\/\/[^\r\n\u2028\u2029]*|\/\*[\s\S]*?\*\/|((?<number>(?:0[xX][\da-fA-F](?:_?[\da-fA-F])*n?|0[bB][01](?:_?[01])*n?|0[oO][0-7](?:_?[0-7])*n?|\d(?:_?\d)*n|(?:\d(?:_?\d)*(?:\.(?:\d(?:_?\d)*)?)?|\.\d(?:_?\d)*)(?:[eE][+-]?\d(?:_?\d)*)?)(?![\p{ID_Continue}$]))|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`|[\p{ID_Continue}$]+|\.{3}|\+\+|--|[^])/gu
  let afterNumber = false
  for (const match of source.matchAll(lex)) {
    const [, token] = match
    if (token === undefined) continue
    if (
      (token === '/' && !afterNumber) ||
      token === '"' ||
      token === "'" ||
      token === '`' ||
      (token.startsWith('`') && token.includes('${'))
    ) {
      return JSON.stringify(source)
    }
    tokens.push(token)
    afterNumber = match.groups?.number !== undefined
  }
  return JSON.stringify(tokens)
}

/**
 * Two FNV-1a 32-bit lanes as 16 hex characters. For declarative model files, hash the source tokens,
 * not comments or whitespace between tokens. Fall back to the original text for ambiguous literals.
 */
export function modelFingerprint(source: string): string {
  if (cachedFingerprint !== undefined && cachedFingerprint.source === source) return cachedFingerprint.value
  const bytes = new TextEncoder().encode(fingerprintText(source))
  const lane = (basis: number) => {
    let hash = basis
    for (const byte of bytes) hash = Math.imul(hash ^ byte, 0x01000193)
    return (hash >>> 0).toString(16).padStart(8, '0')
  }
  const value = lane(0x811c9dc5) + lane((0x811c9dc5 + 0x9e3779b9) >>> 0)
  cachedFingerprint = { source, value }
  return value
}

function escape(text: string): string {
  return text.replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`)
}

/** The file at `path`, never a key `files` inherits, such as `toString`. */
function fileAt(files: Files, path: string): string | Uint8Array | undefined {
  return Object.hasOwn(files, path) ? files[path] : undefined
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function readManifest(files: Files): readonly [Issue, undefined] | readonly [undefined, ExampleManifest] {
  const text = fileAt(files, MANIFEST)
  if (typeof text !== 'string') return [{ file: MANIFEST, message: `${MANIFEST} is missing or not text` }, undefined]
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch (error) {
    return [{ file: MANIFEST, message: `${MANIFEST} is not valid JSON: ${String(error)}` }, undefined]
  }
  const field = (key: string) => (isRecord(value) && typeof value[key] === 'string' ? value[key] : undefined)
  const [title, model, input, weights, trained, table] = ['title', 'model', 'input', 'weights', 'trained', 'table'].map(
    field,
  )
  if (title === undefined || model === undefined || input === undefined || weights === undefined || !trained) {
    const message = `${MANIFEST} needs the string fields title, model, input, weights and trained`
    return [{ file: MANIFEST, message }, undefined]
  }
  return [undefined, { title, model, input, weights, trained, ...(table === undefined ? {} : { table }) }]
}

/** The `{ id, text }` rows of a table file, one JSON object per line, with an issue for each line that breaks. */
function readTable(file: string, text: string): { rows: TableRow[]; byId: Map<string, string>; issues: Issue[] } {
  const rows: TableRow[] = []
  const byId = new Map<string, string>()
  const issues: Issue[] = []
  for (const [index, raw] of text.split('\n').entries()) {
    if (raw.trim() === '') continue
    const line = index + 1
    let value: unknown
    try {
      value = JSON.parse(raw)
    } catch {
      issues.push({
        file,
        line,
        message: 'This line is not valid JSON. Enter one JSON object per line with an "id" and "text".',
      })
      continue
    }
    if (!isRecord(value) || typeof value.id !== 'string' || value.id === '' || typeof value.text !== 'string') {
      issues.push({ file, line, message: 'A table row needs a non-empty string "id" and a string "text".' })
    } else if (byId.has(value.id)) {
      issues.push({ file, line, message: `Another row already uses the id "${value.id}". Choose a different id.` })
    } else {
      byId.set(value.id, value.text)
      rows.push({ id: value.id, text: value.text })
    }
  }
  if (rows.length === 0 && issues.length === 0)
    issues.push({ file, message: 'Add a row with an "id" and "text" to the table.' })
  return { rows, byId, issues }
}

function isMatch(value: unknown): value is RetrieveMatch {
  return isRecord(value) && typeof value.id === 'string' && typeof value.score === 'number'
}

function renderTags(tokens: readonly Token[], tags: readonly string[]): string {
  return tokens
    .map((token, index) => {
      const tag = tags[index]
      if (tag === undefined) return `<span data-untagged>${escape(token.text)}</span>`
      return `<ruby data-tag="${escape(tag)}">${escape(token.text)}<rt>${escape(tag)}</rt></ruby>`
    })
    .join(' ')
}

function renderOutput(
  head: Head['kind'] | undefined,
  tokens: readonly Token[],
  output: unknown,
  tableById: ReadonlyMap<string, string>,
): string {
  if (head === 'retrieve' && Array.isArray(output)) {
    const top = output.length <= TOP ? output : output.slice(0, TOP)
    if (top.every(isMatch)) {
      const items = top.map((match) => {
        const text = tableById.get(match.id)
        const label = text === undefined ? '' : ` <span>${escape(text)}</span>`
        return `<li><code>${escape(match.id)}</code>${label} <data value="${match.score}"><span data-score>Score </span>${match.score.toFixed(3)}</data></li>`
      })
      return `<ol data-ranking>${items.join('')}</ol>`
    }
  }
  if (head === 'tag' && Array.isArray(output) && output.every((tag) => typeof tag === 'string')) {
    return `<p data-tags>${renderTags(tokens, output)}</p>`
  }
  if (head === 'pooled' && typeof output === 'string') return `<p data-class>${escape(output)}</p>`
  if (head === 'pooled' && Array.isArray(output) && output.every((value) => typeof value === 'number')) {
    return `<ol data-values>${output.map((value) => `<li><data value="${value}">${value.toFixed(3)}</data></li>`).join('')}</ol>`
  }
  return `<pre>${escape(JSON.stringify(output))}</pre>`
}

async function run(files: Files): Promise<Rendered> {
  const [manifestIssue, manifest] = readManifest(files)
  if (manifestIssue) return { html: '', issues: [manifestIssue] }

  const source = fileAt(files, manifest.model)
  if (typeof source !== 'string') {
    return { html: '', issues: [{ file: manifest.model, message: `${manifest.model} is missing or not text` }] }
  }
  if (modelFingerprint(source) !== manifest.trained) {
    const message = `The model definition changed, so the trained weights no longer match it. The model needs training: run \`pnpm examples\` to train ${manifest.model} again. The playground runs only the trained model.`
    return {
      html: `<p data-needs-training role="alert">${escape(message)}</p>`,
      issues: [{ file: manifest.model, message }],
    }
  }

  const weights = fileAt(files, manifest.weights)
  if (weights === undefined || typeof weights === 'string') {
    return { html: '', issues: [{ file: manifest.weights, message: `${manifest.weights} is missing or not bytes` }] }
  }

  const tableFile = manifest.table
  let tableText: string | undefined
  if (tableFile !== undefined) {
    const text = fileAt(files, tableFile)
    if (typeof text !== 'string') {
      return { html: '', issues: [{ file: tableFile, message: `${tableFile} is missing or not text` }] }
    }
    tableText = text
  }

  const issues: Issue[] = []
  const hit =
    cachedModel !== undefined &&
    cachedModel.tableFile === tableFile &&
    cachedModel.tableText === tableText &&
    sameBytes(weights, cachedModel.weights)
      ? cachedModel
      : undefined

  let tableRows: TableRow[] = []
  let tableById: ReadonlyMap<string, string> = EMPTY_MAP
  let tableIssues: readonly Issue[] = []
  if (hit !== undefined) {
    tableById = hit.tableById
    tableIssues = hit.tableIssues
    issues.push(...tableIssues)
  } else if (tableFile !== undefined && tableText !== undefined) {
    const read = readTable(tableFile, tableText)
    tableRows = read.rows
    tableById = read.byId
    tableIssues = read.issues
    issues.push(...tableIssues)
    if (tableRows.length === 0) return { html: '', issues }
  }

  const input = fileAt(files, manifest.input)
  if (typeof input !== 'string') {
    return {
      html: '',
      issues: [...issues, { file: manifest.input, message: `${manifest.input} is missing or not text` }],
    }
  }
  const lines = input
    .split('\n')
    .map((text, index) => ({ text: text.trim(), line: index + 1 }))
    .filter(({ text }) => text !== '')
  if (lines.length === 0) {
    const message = `Add a line to ${manifest.input} to see a prediction.`
    issues.push({ file: manifest.input, message })
    return { html: `<p role="status">${escape(message)}</p>`, issues }
  }

  let entry: CachedModel | undefined
  let model: Model
  if (hit !== undefined) {
    hit.inUse++
    entry = hit
    model = hit.model
  } else {
    const weightsCopy = weights.slice()
    model = await loadModel(weightsCopy, { backend: 'cpu', ...(tableRows.length > 0 ? { table: tableRows } : {}) })
    if (model.inspect().head !== undefined) {
      const next: CachedModel = {
        weights: weightsCopy,
        tableFile,
        tableText,
        tableById,
        tableIssues,
        model,
        inUse: 1,
        evicted: false,
      }
      const previous = cachedModel
      cachedModel = next
      entry = next
      if (previous !== undefined) {
        previous.evicted = true
        if (previous.inUse === 0) await previous.model.destroy()
      }
    }
  }

  try {
    const { inputMax, head } = model.inspect()
    const parts: string[] = []
    for (const { text, line } of lines) {
      const [error, output] = head === 'retrieve' ? await model.run(text, { limit: TOP }) : await model.run(text)
      if (error) {
        const message = `${error.code}: ${error.message}`
        if (error.code.startsWith('WEIGHTS_') || error.code === 'RUN_TABLE_MISSING') {
          const file = error.code === 'RUN_TABLE_MISSING' ? (manifest.table ?? MANIFEST) : manifest.weights
          issues.push({ file, message })
          break
        }
        issues.push({ file: manifest.input, line, message })
        continue
      }
      const tokens = tokenize(text)
      let warning = ''
      if (inputMax !== undefined && tokens.length > inputMax) {
        const message = `Only the first ${inputMax} of ${tokens.length} tokens were used. Split this line to include the rest.`
        issues.push({ file: manifest.input, line, message })
        warning = `<p data-limit>${message}</p>`
      }
      const query = head === 'tag' ? '' : `<q>${escape(text)}</q>`
      const score = head === 'retrieve' ? '<span aria-hidden="true">Score</span>' : ''
      const heading = `<h2><span>Line ${line}</span>${query}${score}</h2>`
      parts.push(
        `<section data-line="${line}">${heading}${warning}${renderOutput(head, tokens, output, tableById)}</section>`,
      )
    }
    const html = parts.join('\n')
    return issues.length > 0 ? { html, issues } : { html }
  } finally {
    if (entry !== undefined) await releaseModel(entry)
    else await model.destroy()
  }
}

/** Runs the example in `files` on its edited input and returns the output as HTML, with an issue for each problem. */
export default async function render(files: Files): Promise<Rendered> {
  let result: Rendered
  try {
    result = await run(files)
  } catch (error) {
    result = {
      html: '',
      issues: [{ message: `The playground failed: ${error instanceof Error ? error.message : String(error)}` }],
    }
  }
  const issue = result.issues?.at(-1)
  if (result.html || !issue) return result
  const location = [issue.file, issue.line && `Line ${issue.line}`].filter(Boolean).join(' · ')
  const label = location ? `<strong>${escape(location)}</strong> ` : ''
  const html = `<p data-problem role="alert">${label}${escape(issue.message)}</p><p>Open Issues for details.</p>`
  return { ...result, html }
}
