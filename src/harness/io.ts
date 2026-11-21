// The only module in src/ that opens data files. Refuses the test folder unless the guard calls it. Owner: H1.

import type { Project } from '../types.ts'

/** Reads a data file outside the test folder. */
export function readDataFile(_project: Project, _path: string): Promise<string> {
  throw new Error('not implemented: H1')
}
