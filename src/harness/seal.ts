// Level 3: encrypt the test set so only CI can read it. Owner: H5.

import type { CommandContext, Diagnostic, Project } from '../types.ts'

/** Encrypts the test files, writes the key outside the tree and the promote workflow. */
export function sealTestSet(_ctx: CommandContext, _project: Project): Promise<number> {
  throw new Error('not implemented: H5')
}

/**
 * The static level 3 checks `doctor` runs when `gate.json` is at level 3: no plaintext test file, the ciphertext
 * hashes in the lock, the promote workflow present. Reads and decrypts nothing.
 */
export function checkSeal(_project: Project): Promise<Diagnostic[]> {
  throw new Error('not implemented: H5')
}
