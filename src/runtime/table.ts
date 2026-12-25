// A retrieve head's table, checked and encoded once through the shared tower. Owner: RH1.
// `loadModel` and the harness's scoring both encode with this, on the one forward pass, so the row vectors the
// runtime scores against are bitwise those the harness scored on dev. Browser-safe.

import { engineError } from '../load-errors.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, forward } from '../kit/forward.ts'
import type { ModelPlan, TableRow } from '../types.ts'

/** The table's ids in table order and their row vectors, `vectors[r * size + i]`. */
export interface EncodedTable {
  readonly ids: readonly string[]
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

/** Encodes every row with the one forward pass: its text featurized, then the tower to `size` values. */
export function encodeTable(modelPlan: ModelPlan, weights: Float32Array, table: readonly TableRow[]): EncodedTable {
  const size = modelPlan.outWidth
  const vectors = new Float32Array(table.length * size)
  // Every row reuses one rows buffer and one scratch. A text has at most one token per UTF-16 unit, so short tables
  // stay cheap under a large `input.max`.
  const texts = table.map((row) => row.text)
  let maxTokens = 0
  for (const text of texts) maxTokens = Math.max(maxTokens, Math.min(text.length, modelPlan.maxTokens))
  const buffer = new Int32Array(maxTokens * modelPlan.slots)
  const scratch = createForwardScratch(modelPlan, maxTokens)
  for (const [index, text] of texts.entries()) {
    const { rows, count } = featurize(modelPlan.definition.input, text, buffer)
    const out = forward(modelPlan, weights, rows, count, undefined, undefined, scratch)
    // `out` is a scratch buffer the next row overwrites, and longer than one vector.
    vectors.set(out.subarray(0, size), index * size)
  }
  return { ids: table.map((row) => row.id), rows: table.length, size, vectors }
}
