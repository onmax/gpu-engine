// The dev-only tries log. Owner: H3.

import type { Project, TriesRow } from '../types.ts'

/** Appends one row to `tries.jsonl`. Rejects any key matching /test/i with `DATA_TEST_PRINTED`. */
export function appendTry(_project: Project, _row: TriesRow): Promise<void> {
  throw new Error('not implemented: H3')
}
