// Ship checks: size with weights, zero dependencies, allowed files. Owner: S1.

import type { Diagnostic, Project } from '../types.ts'

/** Runs the ship checks on a built model package. */
export function checkShip(_project: Project): Promise<Diagnostic[]> {
  throw new Error('not implemented: S1')
}
