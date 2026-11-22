// `gpu-engine inspect`: tokens, feature rows, raw output, decoded result, backend and reason for one input.
// Owner: H6. SPEC.md section 6 (Inspect). Opens no data file but the retrieve table and takes no digest, so the test
// set is never touched.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { engineError, formatDiagnostic } from '../errors.ts'
import { featurize, rowLayout } from '../kit/featurize.ts'
import { definitionHash } from '../kit/plan.ts'
import { tokenize } from '../kit/tokenize.ts'
import { decode as decodeWeights } from '../kit/weights.ts'
import { loadModel, runLogits } from '../runtime/load.ts'
import type {
  CommandContext,
  FeatureBlock,
  FeatureRows,
  Head,
  ModelDefinition,
  Project,
  TableRow,
  Token,
} from '../types.ts'
import { readTableRows } from './dataset.ts'
import { CANDIDATE_WEIGHTS } from './loop.ts'
import { loadProject } from './project.ts'
import { weightsPath } from './report.ts'

interface WeightsSource {
  readonly path: string
  readonly bytes: Uint8Array
  readonly promoted: boolean
  /** Why this file runs, when it is not simply the promoted file. */
  readonly note?: string
}

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

async function readOptional(path: string): Promise<Uint8Array | undefined> {
  try {
    return await readFile(path)
  } catch (error) {
    if (isMissingFile(error)) return undefined
    throw error
  }
}

/** The definition hash a weights file carries, or `undefined` when the file does not decode. */
function carriedHash(bytes: Uint8Array): string | undefined {
  try {
    return decodeWeights(bytes).hash
  } catch {
    return undefined
  }
}

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
  return a.byteLength === b.byteLength && a.every((byte, index) => byte === b[index])
}

/**
 * The weights that belong to the model file: the candidate of the last `loop` when it was trained from it, else the
 * promoted file when that one was. When neither was, the candidate, else the promoted file, so the run reports
 * `WEIGHTS_DEFINITION_MISMATCH`. Without either, `PROMOTE_CANDIDATE_MISSING`.
 */
async function weightsSource(project: Project): Promise<WeightsSource> {
  const own = definitionHash(project.model)
  const promotedPath = weightsPath(project.model.name)
  const promoted = await readOptional(join(project.dir, promotedPath))
  const candidate = await readOptional(join(project.dir, CANDIDATE_WEIGHTS))
  const loopNote = 'running the candidate of the last `gpu-engine loop`'
  if (candidate !== undefined && carriedHash(candidate) === own) {
    if (promoted !== undefined && sameBytes(candidate, promoted)) {
      return { path: promotedPath, bytes: promoted, promoted: true }
    }
    let note = `nothing is promoted (${promotedPath} does not exist); ${loopNote}`
    if (promoted !== undefined) {
      note =
        carriedHash(promoted) === own
          ? `${loopNote}, not the promoted ${promotedPath}`
          : `${promotedPath} was promoted from another model definition; ${loopNote}, trained from the model file`
    }
    return { path: CANDIDATE_WEIGHTS, bytes: candidate, promoted: false, note }
  }
  if (promoted !== undefined && (carriedHash(promoted) === own || candidate === undefined)) {
    return { path: promotedPath, bytes: promoted, promoted: true }
  }
  if (candidate !== undefined) {
    const note = promoted === undefined ? `nothing is promoted (${promotedPath} does not exist); ${loopNote}` : loopNote
    return { path: CANDIDATE_WEIGHTS, bytes: candidate, promoted: false, note }
  }
  throw engineError(
    'PROMOTE_CANDIDATE_MISSING',
    `nothing is promoted (${promotedPath} does not exist) and there is no candidate (${CANDIDATE_WEIGHTS})`,
  )
}

const quote = (text: string) => JSON.stringify(text)

function featureName(block: FeatureBlock): string {
  const { feature } = block
  if (feature.kind === 'hash') return `hash(${feature.buckets}, k ${feature.k})`
  if (feature.kind === 'flag') return `flag ${feature.name}`
  return 'shape'
}

function tokenLines(tokens: readonly Token[], max: number): string[] {
  const kept = tokens.slice(0, max)
  const width = Math.max(0, ...kept.map((token) => quote(token.text).length))
  const lines = [`tokens: ${tokens.length} (input.max ${max})`]
  for (const [index, token] of kept.entries()) {
    lines.push(
      `  ${String(index).padStart(String(kept.length - 1).length)}  ${quote(token.text).padEnd(width)}  ${token.start}-${token.end}`,
    )
  }
  const cut = tokens.length - kept.length
  if (cut > 0) lines.push(`  ${cut} more after input.max: no feature rows and no output`)
  return lines
}

function featureLines(definition: ModelDefinition, tokens: readonly Token[], rows: FeatureRows): string[] {
  const { blocks } = rowLayout(definition.input)
  const summary = blocks.map((block) => `${featureName(block)} ${block.slots}`).join(', ')
  const lines = [`feature rows: ${rows.slots} slots per token (${summary}), embedding row per slot, - when empty`]
  const width = Math.max(0, ...tokens.slice(0, rows.count).map((token) => quote(token.text).length))
  for (let index = 0; index < rows.count; index++) {
    const parts = blocks.map((block) => {
      const slots: string[] = []
      for (let slot = block.slot; slot < block.slot + block.slots; slot++) {
        const row = rows.rows[index * rows.slots + slot] ?? -1
        slots.push(row < 0 ? '-' : String(row))
      }
      return `${featureName(block)} [${slots.join(', ')}]`
    })
    lines.push(
      `  ${String(index).padStart(String(rows.count - 1).length)}  ${quote(tokens[index]?.text ?? '').padEnd(width)}  ${parts.join('  ')}`,
    )
  }
  return lines
}

/** The name of each logit of one output row: the labels, the outputs, or the table rows. */
function outputNames(head: Head, width: number, table: readonly TableRow[] | undefined): string[] {
  if ('labels' in head) return [...head.labels]
  if (head.kind === 'retrieve' && table !== undefined && table.length === width) return table.map((row) => row.id)
  return Array.from({ length: width }, (_, index) => `output ${index}`)
}

const value = (number: number) => number.toFixed(4)

function rawLines(
  head: Head,
  logits: Float32Array,
  count: number,
  tokens: readonly Token[],
  table: readonly TableRow[] | undefined,
): string[] {
  if (head.kind === 'tag') {
    const names = outputNames(head, head.labels.length, table)
    const lines = [
      `raw output: ${logits.length} logits, one per label (${names.join(', ')}) for each of ${count} tokens`,
    ]
    const width = Math.max(0, ...tokens.slice(0, count).map((token) => quote(token.text).length))
    for (let index = 0; index < count; index++) {
      const row = names.map((name, label) => `${name} ${value(logits[index * names.length + label] ?? Number.NaN)}`)
      lines.push(
        `  ${String(index).padStart(String(count - 1).length)}  ${quote(tokens[index]?.text ?? '').padEnd(width)}  ${row.join('  ')}`,
      )
    }
    return lines
  }
  const names = outputNames(head, logits.length, table)
  return [
    `raw output: ${logits.length} logits for the whole input`,
    ...names.map((name, index) => `  ${name}  ${value(logits[index] ?? Number.NaN)}`),
  ]
}

/** The definition hash the weights file carries, and the model file's when the two differ. None for an unreadable file. */
function definitionLine(bytes: Uint8Array, definition: ModelDefinition): string | undefined {
  // An unreadable file: loadModel reports it with its diagnostic.
  const carried = carriedHash(bytes)
  if (carried === undefined) return undefined
  const own = definitionHash(definition)
  return carried === own ? `definition: ${carried}` : `definition: ${carried}; the model file hashes to ${own}`
}

function json(data: unknown): string {
  return JSON.stringify(data) ?? String(data)
}

/** Shows what the model does with one input. Never reads the test set. */
export async function runInspect(ctx: CommandContext): Promise<number> {
  const [text = ''] = ctx.positionals
  const project = await loadProject(ctx.dir)
  const definition = project.model
  const tokens = tokenize(text)
  const rows = featurize(definition.input, text)
  ctx.print(`input: ${quote(text)} (every flag off)`)
  for (const line of tokenLines(tokens, definition.input.max)) ctx.print(line)
  for (const line of featureLines(definition, tokens, rows)) ctx.print(line)

  const source = await weightsSource(project)
  const kind = source.promoted ? 'promoted, ' : ''
  ctx.print(`weights: ${source.path} (${kind}${source.bytes.byteLength} bytes)`)
  if (source.note !== undefined) ctx.print(`note: ${source.note}`)
  const hashLine = definitionLine(source.bytes, definition)
  if (hashLine !== undefined) ctx.print(hashLine)
  const table = await readTableRows(project)
  const model = await loadModel(source.bytes, {
    backend: 'auto',
    definition,
    ...(table === undefined ? {} : { table }),
  })
  const [error, raw] = await runLogits(model, text)
  const [runError, output] = error === undefined ? await model.run(text) : [error, undefined]
  if (raw !== undefined)
    for (const line of rawLines(definition.head, raw.logits, raw.count, tokens, table)) ctx.print(line)
  if (runError === undefined) {
    ctx.print(`head output: ${json(output)}`)
    const { decode } = project.evaluation
    ctx.print(
      decode === undefined
        ? `decoded result: ${json(output)} (the eval has no decode)`
        : `decoded result: ${json(decode(output, text))}`,
    )
  }
  const { backend, reason } = model.inspect()
  ctx.print(`backend: ${backend}`)
  ctx.print(`reason: ${reason}`)
  if (runError === undefined) return 0
  ctx.printError(formatDiagnostic(runError))
  return 1
}
