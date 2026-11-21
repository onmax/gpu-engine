// Level 3: encrypt the test set so only CI can read it. Owner: H5.

import type { CommandContext, Project } from '../types.ts'

/** Encrypts the test files, writes the key outside the tree and the promote workflow. */
export function sealTestSet(_ctx: CommandContext, _project: Project): Promise<number> {
  throw new Error('not implemented: H5')
}
