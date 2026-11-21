// Datasets, the lock and the section 7 data checks. Owner: H2.

import type { CommandContext, Diagnostic, Project } from '../types.ts'

/** Runs every data check and returns its diagnostics. Names files and counts, never examples. */
export function checkData(_ctx: CommandContext, _project: Project): Promise<Diagnostic[]> {
  throw new Error('not implemented: H2')
}
