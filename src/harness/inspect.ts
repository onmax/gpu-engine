// `gpu-engine inspect`: tokens, feature rows, raw output, decoded result, backend. Owner: H6.

import type { CommandContext } from '../types.ts'

/** Shows what the model does with one input. Never reads the test set. */
export function runInspect(_ctx: CommandContext): Promise<number> {
  throw new Error('not implemented: H6')
}
