// `gpu-engine doctor`: every static check, each finding with why and fix. Owner: H6.

import type { CommandContext } from '../types.ts'

/** Runs every static check. Exit 1 on any finding. */
export function runDoctor(_ctx: CommandContext): Promise<number> {
  throw new Error('not implemented: H6')
}
