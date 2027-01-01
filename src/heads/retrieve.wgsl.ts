import { INVOCATION, WORKGROUP, workgroups } from '../kit/dispatch.ts'
import type { WgslPass } from '../kit/ops.ts'

/**
 * The score step on WGSL: one pass, one invocation per table row. It reads the query from the tower's output (binding
 * 2) and the row vectors from the weights buffer (binding 0), where they start at `tableOffset`, after the model's
 * parameters, and writes `rows` scores.
 */
export function scoreWgsl(size: number, rows: number, tableOffset: number): readonly WgslPass[] {
  return [
    {
      label: 'retrieve score',
      code: /* wgsl */ `
const SIZE: u32 = ${size}u;
const ROWS: u32 = ${rows}u;
const TABLE: u32 = ${tableOffset}u;

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let r = ${INVOCATION};
  if (r >= ROWS) {
    return;
  }
  let query = id.z * SIZE;
  var sum = 0.0;
  for (var i = 0u; i < SIZE; i++) {
    sum += input[query + i] * weights[TABLE + r * SIZE + i];
  }
  output[id.z * ROWS + r] = sum;
}
`,
      dispatch: (_n, count) => workgroups(rows, count),
    },
  ]
}
