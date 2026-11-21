// `gpu-engine promote`: the only command that reads the test set. Owner: H4 (`--seal`: H5).

import type { CommandContext } from '../types.ts'

/** Promotes the candidate, or with `--verify` checks the committed promotion without reading test data. */
export function runPromote(_ctx: CommandContext): Promise<number> {
  throw new Error('not implemented: H4')
}
