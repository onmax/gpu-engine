// The whole table encoded in one synchronous stretch, for the harness and the tests. Its own module, so that a bundle of
// `src/index.ts`, which encodes in slices, does not carry it. Browser-safe.

import type { ModelPlan, TableRow } from '../types.ts'
import { encodeRows, type EncodedTable } from './table.ts'

/** Encodes the whole table in one stretch, with the same loop as `loadModel`. */
export function encodeTable(modelPlan: ModelPlan, weights: Float32Array, table: readonly TableRow[]): EncodedTable {
  const encoding = encodeRows(modelPlan, weights, table)
  let step = encoding.next()
  while (step.done !== true) step = encoding.next()
  return step.value
}
