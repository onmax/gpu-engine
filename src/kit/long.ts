// WGSL for a model whose `input.max` is large (SPEC.md section 9, Long inputs). Browser-safe.

import { INVOCATION, WORKGROUP, workgroups } from './dispatch.ts'
import type { WgslIo, WgslPass } from './ops.ts'

/** The `input.max` from which a model gets the shaders for long inputs. */
export const LONG = 1024

/**
 * `W x + b` for every token and for `count` matrices `[out, in]`, each followed by its bias, that start at `first` in
 * the parameter array. Undefined for a model of short inputs, and when a row or a bias would not start on a multiple of
 * 4 floats: the op then keeps its plain product.
 *
 * An invocation takes 4 tokens by 4 outputs of one matrix, so it reads half a vector per vector product where a scalar
 * loop reads two floats per product. A workgroup covers 8 by 8 of those blocks, which share their rows and tokens.
 * `store` gets the 4 sums `z` of token `t` that start at output `4 * q` of matrix `m`; the write bindings hold vectors.
 */
export function productWgsl(
  label: string,
  io: WgslIo,
  [inWidth, outWidth, first, count]: readonly [inWidth: number, outWidth: number, first: number, count: number],
  store: string,
): WgslPass | undefined {
  if (io.maxTokens < LONG || [inWidth, outWidth, first].some((value) => value % 4 !== 0)) return undefined
  const quads = outWidth / 4
  const tiles = Math.ceil(quads / 8)
  return {
    label,
    code: /* wgsl */ `
const IN_WIDTH: u32 = ${inWidth / 4}u;

struct Params { n: u32 }

@group(0) @binding(0) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> temp: array<vec4<f32>>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = ${INVOCATION};
  let tile = index / ${WORKGROUP * count}u;
  let m = index / ${WORKGROUP}u % ${count}u;
  let q = tile % ${tiles}u * 8u + index % 8u;
  let first = (tile / ${tiles}u * 8u + index / 8u % 8u) * 4u;
  if (first >= params.n || q >= ${quads}u) {
    return;
  }
  let matrix = ${first / 4}u + m * ${(outWidth * (inWidth + 1)) / 4}u;
  let row = matrix + q * 4u * IN_WIDTH;
  let b = weights[matrix + ${outWidth}u * IN_WIDTH + q];
  var sums = array<vec4<f32>, 4>(b, b, b, b);
  for (var i = 0u; i < IN_WIDTH; i++) {
    let w = mat4x4<f32>(weights[row + i], weights[row + IN_WIDTH + i], weights[row + 2u * IN_WIDTH + i], weights[row + 3u * IN_WIDTH + i]);
    for (var k = 0u; k < 4u; k++) {
      sums[k] += input[(first + k) * IN_WIDTH + i] * w;
    }
  }
  for (var k = 0u; k < min(4u, params.n - first); k++) {
    let t = first + k;
    let z = sums[k];
    ${store}
  }
}
`,
    dispatch: (n) => workgroups(count * Math.ceil(n / 32) * tiles * WORKGROUP),
  }
}
