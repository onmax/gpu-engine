// Scores the model, the baselines and the oracle on a set. Owner: H3.

import type { Example, Project, ScoreTable } from '../types.ts'

/** One table per split: model, baselines and oracle per named set. */
export function evaluate(
  _project: Project,
  _weights: Float32Array,
  _sets: Readonly<Record<string, readonly Example[]>>,
): Promise<ScoreTable> {
  throw new Error('not implemented: H3')
}
