// Gate lines: floors against the promoted scores, budgets, data hashes. Owner: H3.

import type { GateFile, GateLine, Project, ScoreTable } from '../types.ts'

/** The gate lines for a scored candidate. */
export function gateLines(_project: Project, _gate: GateFile, _dev: ScoreTable, _test?: ScoreTable): GateLine[] {
  throw new Error('not implemented: H3')
}
