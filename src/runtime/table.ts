// A retrieve head's table, checked and encoded once through the shared tower. Owner: RH1.
// `loadModel` and the harness's scoring both encode with this, on the one forward pass, so the row vectors the
// runtime scores against are bitwise those the harness scored on dev. Browser-safe.

import { engineError } from '../load-errors.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, forward } from '../kit/forward.ts'
import type { ModelPlan, TableRow } from '../types.ts'

/** The table's ids and texts in table order and their row vectors, `vectors[r * size + i]`. */
export interface EncodedTable {
  readonly ids: readonly string[]
  /** Each row's text, kept so `reencodeTable` can tell which rows are already encoded. */
  readonly texts: readonly string[]
  readonly rows: number
  readonly size: number
  readonly vectors: Float32Array
}

/**
 * The table rows, or `RUN_TABLE_MISSING` when there are none or a row is not `{ id, text }` with a non-empty string
 * `id` that no earlier row used and a string `text`. Names the row by position, never its text.
 */
export function checkTable(table: unknown): readonly TableRow[] {
  if (!Array.isArray(table) || table.length === 0) {
    throw engineError('RUN_TABLE_MISSING', 'a retrieve model needs `table`, a non-empty array of { id, text } rows')
  }
  const rows: readonly unknown[] = table
  const seen = new Set<string>()
  const checked: TableRow[] = []
  for (const [index, row] of rows.entries()) {
    const id: unknown = typeof row === 'object' && row !== null && 'id' in row ? row.id : undefined
    const text: unknown = typeof row === 'object' && row !== null && 'text' in row ? row.text : undefined
    if (typeof id !== 'string' || id === '' || typeof text !== 'string') {
      throw engineError('RUN_TABLE_MISSING', `table[${index}] is not a { id, text } row with a non-empty string id`)
    }
    if (seen.has(id)) throw engineError('RUN_TABLE_MISSING', `table[${index}] repeats the id of an earlier row`)
    seen.add(id)
    checked.push({ id, text })
  }
  return checked
}

/** Writes the vector of each `texts[k]` at row `at[k]` of `vectors`, or at row `k` without `at`. */
function encodeTexts(
  modelPlan: ModelPlan,
  weights: Float32Array,
  vectors: Float32Array,
  texts: readonly string[],
  at?: readonly number[],
): void {
  const size = modelPlan.outWidth
  // Every text reuses one rows buffer and one scratch. A text has at most one token per UTF-16 unit, so short tables
  // stay cheap under a large `input.max`.
  let maxTokens = 0
  for (const text of texts) maxTokens = Math.max(maxTokens, Math.min(text.length, modelPlan.maxTokens))
  const buffer = new Int32Array(maxTokens * modelPlan.slots)
  const scratch = createForwardScratch(modelPlan, maxTokens)
  for (const [index, text] of texts.entries()) {
    const { rows, count } = featurize(modelPlan.definition.input, text, buffer)
    const out = forward(modelPlan, weights, rows, count, undefined, undefined, scratch)
    // `out` is a scratch buffer the next text overwrites, and longer than one vector.
    vectors.set(out.subarray(0, size), (at?.[index] ?? index) * size)
  }
}

/** Encodes every row with the one forward pass: its text featurized, then the tower to `size` values. */
export function encodeTable(modelPlan: ModelPlan, weights: Float32Array, table: readonly TableRow[]): EncodedTable {
  const size = modelPlan.outWidth
  const vectors = new Float32Array(table.length * size)
  const texts = table.map((row) => row.text)
  encodeTexts(modelPlan, weights, vectors, texts)
  return { ids: table.map((row) => row.id), texts, rows: table.length, size, vectors }
}

/**
 * What `encodeTable` returns for `table`, copying the vector of every text `previous` holds and encoding each other
 * text once. A vector depends on the text and the weights alone, so a copied one is bitwise the encoded one.
 */
export function reencodeTable(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
  previous: EncodedTable,
): EncodedTable {
  const { size } = previous
  const vectors = new Float32Array(table.length * size)
  // Rows whose text stayed in place are done with one copy; the rest are looked up by text.
  vectors.set(previous.vectors.subarray(0, vectors.length))
  const moved: number[] = []
  const held = new Map<string, number | undefined>()
  for (const [index, { text }] of table.entries()) {
    if (text === previous.texts[index]) continue
    moved.push(index)
    held.set(text, undefined)
  }
  if (moved.length > 0) {
    for (const [index, text] of previous.texts.entries()) if (held.has(text)) held.set(text, index)
  }
  const fresh = new Map<string, number>()
  const twins: (readonly [index: number, first: number])[] = []
  for (const index of moved) {
    const text = table[index]?.text ?? ''
    const from = held.get(text)
    const twin = fresh.get(text)
    if (from !== undefined) vectors.set(previous.vectors.subarray(from * size, (from + 1) * size), index * size)
    else if (twin !== undefined) twins.push([index, twin])
    else fresh.set(text, index)
  }
  if (fresh.size > 0) encodeTexts(modelPlan, weights, vectors, [...fresh.keys()], [...fresh.values()])
  for (const [index, twin] of twins) vectors.copyWithin(index * size, twin * size, (twin + 1) * size)
  return { ids: table.map((row) => row.id), texts: table.map((row) => row.text), rows: table.length, size, vectors }
}
