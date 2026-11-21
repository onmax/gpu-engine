// `gpu-engine parity`: trainer equals CPU equals WGSL on dev and edge fixtures. Owner: P0.

import type { CommandContext } from '../types.ts'

/** Compares backends on the promoted weights and writes `parity.json`. */
export function runParity(_ctx: CommandContext): Promise<number> {
  throw new Error('not implemented: P0')
}
