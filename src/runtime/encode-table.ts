// The whole table encoded in one synchronous stretch, for the harness and the tests. Its own module, so that a bundle of
// `src/index.ts`, which encodes in slices, does not carry it. Browser-safe.

import type { ModelPlan, TableRow } from '../types.ts'
import { encodeVectors, type EncodedTable } from './table.ts'

/**
 * Encodes every row with the one forward pass, pausing at `encodeVectors` slices.
 * @yields At the pauses of `encodeVectors`.
 */
export function* encodeRows(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
): Generator<undefined, EncodedTable, undefined> {
  const len = table.length
  const ids: string[] = []
  const texts: string[] = []
  ids.length = len
  texts.length = len
  for (let i = 0; i < len; i++) {
    const row = table[i]!
    ids[i] = row.id
    texts[i] = row.text
  }
  const vectors = yield* encodeVectors(modelPlan, weights, texts)
  return { ids, rows: len, size: modelPlan.outWidth, vectors }
}

/** Encodes the whole table in one stretch, with the same loop as `loadModel`. */
export function encodeTable(modelPlan: ModelPlan, weights: Float32Array, table: readonly TableRow[]): EncodedTable {
  const encoding = encodeRows(modelPlan, weights, table)
  let step = encoding.next()
  while (step.done !== true) step = encoding.next()
  return step.value
}
