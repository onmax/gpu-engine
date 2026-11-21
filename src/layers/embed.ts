// `embed` layer: forward pass and WGSL template.
//
// y[t, o] = b[o] + sum over the token's slots s of table[rows[t, s], o], with table of shape [rows, size].
// A slot of -1 is empty. A row outside the table counts as empty too, on the CPU and in WGSL alike.

import type { ForwardOp, WgslPass } from '../kit/ops.ts'
import type { EmbedLayer, OpPlan } from '../types.ts'

const WORKGROUP = 64

/** Offsets of the table and the bias in the parameter array, and the row count of the table. */
export function embedTensors(op: OpPlan<EmbedLayer>): {
  readonly table: number
  readonly bias: number
  readonly rows: number
} {
  const [table, bias] = op.tensors
  if (!table || !bias) throw new Error(`embed op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { table: table.offset, bias: bias.offset, rows: table.shape[0] ?? 0 }
}

export const embed: ForwardOp<EmbedLayer> = {
  forward(op, w, x, n, cache) {
    const { inWidth: slots, outWidth: size } = op
    const { table, bias, rows } = embedTensors(op)
    const y = new Float32Array(n * size)
    const sum = new Float64Array(size)
    for (let t = 0; t < n; t++) {
      for (let o = 0; o < size; o++) sum[o] = w[bias + o] ?? 0
      for (let s = 0; s < slots; s++) {
        const row = x[t * slots + s] ?? -1
        if (row < 0 || row >= rows) continue
        const at = table + row * size
        for (let o = 0; o < size; o++) sum[o] = (sum[o] ?? 0) + (w[at + o] ?? 0)
      }
      y.set(sum, t * size)
    }
    if (cache) cache.set('rows', x)
    return y
  },

  wgsl(op) {
    const { inWidth: slots, outWidth: size } = op
    const { table, bias, rows } = embedTensors(op)
    const code = /* wgsl */ `
const SLOTS: u32 = ${slots}u;
const SIZE: u32 = ${size}u;
const ROWS: i32 = ${rows};
const TABLE: u32 = ${table}u;
const BIAS: u32 = ${bias}u;

struct Params { n: u32 }

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<i32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.n * SIZE) {
    return;
  }
  let t = index / SIZE;
  let o = index % SIZE;
  var z = weights[BIAS + o];
  for (var s = 0u; s < SLOTS; s++) {
    let row = input[t * SLOTS + s];
    if (row >= 0 && row < ROWS) {
      z += weights[TABLE + u32(row) * SIZE + o];
    }
  }
  output[index] = z;
}
`
    const pass: WgslPass = {
      label: `embed ${op.index}`,
      code,
      dispatch: (n) => [Math.ceil((n * size) / WORKGROUP), 1, 1],
    }
    return [pass]
  },
}
