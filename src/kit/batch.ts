// The batch form of a WGSL pass (src/kit/ops.ts, `WgslPass.batch`): one dispatch over `count` runs of `n` tokens each,
// laid out back to back. SPEC.md section 9, WebGPU pipeline, says when the runtime uses it.

import type { WgslPass } from './ops.ts'

/** The uniform of a batch pass: `n` is the tokens of all runs together, `count` the runs and `length` the tokens of each. */
export const BATCH_PARAMS = 'struct Params { n: u32, count: u32, length: u32 }'

/** Gives a pass that reads one token per invocation its batch form: the same module over the tokens of every run. */
export function tokenwise(pass: WgslPass): WgslPass {
  return { ...pass, batch: { code: pass.code, dispatch: (n, count) => pass.dispatch(n * count) } }
}
