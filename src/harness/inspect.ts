// `gpu-engine inspect`: tokens, feature rows, raw output, decoded result, backend and reason for one input.
// Owner: H6. SPEC.md section 6 (Inspect). Opens no data file but the retrieve table and takes no digest, so the test
// set is never touched.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import * as v from 'valibot'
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
import { readDataFile, rowLines } from './io.ts'
import { object, readJson } from './json.ts'
import { CANDIDATE_WEIGHTS } from './loop.ts'
import { loadProject } from './project.ts'
import { weightsPath } from './report.ts'

interface WeightsSource {
  readonly path: string
  readonly bytes: Uint8Array
  readonly promoted: boolean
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

/** The promoted weights, else the candidate of the last `loop`, else `PROMOTE_CANDIDATE_MISSING`. */
async function weightsSource(project: Project): Promise<WeightsSource> {
  const promoted = weightsPath(project.model.name)
  const bytes = await readOptional(join(project.dir, promoted))
  if (bytes !== undefined) return { path: promoted, bytes, promoted: true }
  const candidate = await readOptional(join(project.dir, CANDIDATE_WEIGHTS))
  if (candidate !== undefined) return { path: CANDIDATE_WEIGHTS, bytes: candidate, promoted: false }
  throw engineError(
    'PROMOTE_CANDIDATE_MISSING',
    `nothing is promoted (${promoted} does not exist) and there is no candidate (${CANDIDATE_WEIGHTS})`,
  )
}

const tableRow: v.GenericSchema<unknown, TableRow> = object({ id: v.string(), text: v.string() })

/** The `{ id, text }` rows of a retrieve model's table, or `undefined` for other heads. */
async function readTable(project: Project): Promise<TableRow[] | undefined> {
  const path = project.evaluation.table
  if (project.model.head.kind !== 'retrieve' || path === undefined) return undefined
  const table: TableRow[] = []
  for (const { line, text } of rowLines(await readDataFile(project, path))) {
    const row = readJson(tableRow, text)
    if (!row.ok) {
      throw engineError('DATA_ROW_INVALID', `${path}:${line} is not a JSON { id, text } table row`, {
        file: path,
        line,
      })
    }
    table.push(row.value)
  }
  return table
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
  let carried: string
  try {
    carried = decodeWeights(bytes).hash
  } catch {
    // loadModel reports the same file with its diagnostic.
    return undefined
  }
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
  if (source.promoted) ctx.print(`weights: ${source.path} (promoted, ${source.bytes.byteLength} bytes)`)
  else {
    ctx.print(`weights: ${source.path} (${source.bytes.byteLength} bytes)`)
    ctx.print(
      `note: nothing is promoted (${weightsPath(definition.name)} does not exist); running the candidate of the last \`gpu-engine loop\``,
    )
  }
  const hashLine = definitionLine(source.bytes, definition)
  if (hashLine !== undefined) ctx.print(hashLine)
  const table = await readTable(project)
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
