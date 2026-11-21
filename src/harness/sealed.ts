// The test-set guard. Owner: H1 (level 3 decrypt path: H5).

import type { CommandContext, Project } from '../types.ts'

/** Hashes, counts and fingerprints of the test set. Never text. */
export interface SealedDigest {
  readonly files: Readonly<Record<string, string>>
  readonly examples: Readonly<Record<string, number>>
  readonly fingerprints: readonly string[]
}

/** Digest of the test set for any command. Logs a `digest` line. */
export function digestSealed(_ctx: CommandContext, _project: Project): Promise<SealedDigest> {
  throw new Error('not implemented: H1')
}

/** Reads the test set. Throws `DATA_TEST_READ` unless `ctx.command` is `promote`. Logs an `examples` line first. */
export function readSealed(_ctx: CommandContext, _project: Project): Promise<unknown> {
  throw new Error('not implemented: H1')
}
