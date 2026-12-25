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

/**
 * UTF-16 units of text between two pauses, about 8 rows of a few words: reading the clock at each such row costs a
 * browser 6% of the encode.
 */
const PAUSE_UNITS = 256

/**
 * Encodes every row with the one forward pass: its text featurized, then the tower to `size` values. Pauses after
 * every `PAUSE_UNITS` of text, so one loop serves the synchronous and the sliced encode. Nothing a pause can change is
 * read after it.
 */
function* encodeRows(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
): Generator<undefined, EncodedTable, undefined> {
  const size = modelPlan.outWidth
  const vectors = new Float32Array(table.length * size)
  // Every row reuses one rows buffer and one scratch. A text has at most one token per UTF-16 unit, so short tables
  // stay cheap under a large `input.max`.
  const texts = table.map((row) => row.text)
  let maxTokens = 0
  for (const text of texts) maxTokens = Math.max(maxTokens, Math.min(text.length, modelPlan.maxTokens))
  const buffer = new Int32Array(maxTokens * modelPlan.slots)
  const scratch = createForwardScratch(modelPlan, maxTokens)
  let units = 0
  for (const [index, text] of texts.entries()) {
    if (units >= PAUSE_UNITS) {
      units = 0
      yield
    }
    units += text.length + 1
    const { rows, count } = featurize(modelPlan.definition.input, text, buffer)
    const out = forward(modelPlan, weights, rows, count, undefined, undefined, scratch)
    // `out` is a scratch buffer the next row overwrites, and longer than one vector.
    vectors.set(out.subarray(0, size), index * size)
  }
  return { ids: table.map((row) => row.id), rows: table.length, size, vectors }
}

/** Encodes the whole table in one synchronous stretch. */
export function encodeTable(modelPlan: ModelPlan, weights: Float32Array, table: readonly TableRow[]): EncodedTable {
  const encoding = encodeRows(modelPlan, weights, table)
  let step = encoding.next()
  while (step.done !== true) step = encoding.next()
  return step.value
}

/** How long the sliced encode holds the thread before it yields: under a third of a 60 Hz frame. */
const SLICE_MS = 5

/**
 * Resolves in a later task. Timers are clamped to 4 ms and throttled in a background tab; a message is not. Each call
 * opens its own channel: Node delivers a message sent from a port's own handler before timers and I/O get a turn. The
 * open port keeps a Node process alive until the message arrives, and closing it releases both ports.
 */
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel()
    const arrive = () => {
      port1.close()
      resolve()
    }
    port1.addEventListener('message', arrive, { once: true })
    port1.start()
    port2.postMessage(undefined)
  })
}

/**
 * `encodeTable` for `loadModel`, with the same vectors: a task runs between slices of about `SLICE_MS`. A clock that
 * stands still never ends a slice, and a runtime without a clock or `MessageChannel` encodes in one stretch.
 */
export async function encodeTableInSlices(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
): Promise<EncodedTable> {
  if (typeof MessageChannel === 'undefined' || typeof performance === 'undefined') {
    return encodeTable(modelPlan, weights, table)
  }
  const encoding = encodeRows(modelPlan, weights, table)
  let sliceEnd = performance.now() + SLICE_MS
  let step = encoding.next()
  while (step.done !== true) {
    if (performance.now() >= sliceEnd) {
      await nextTask()
      sliceEnd = performance.now() + SLICE_MS
    }
    step = encoding.next()
  }
  return step.value
}
