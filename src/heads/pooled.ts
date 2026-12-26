// `pooled` head: forward pass, WGSL template and decode.
//
// Pool, then one linear step for the whole input. Over the `n` tokens of x [n, in]:
//   pooled[i] = mean over t of x[t, i], pooled[in + i] = max over t of x[t, i]   (both 0 when n is 0)
//   logits[o] = b[o] + sum over j of W[o, j] * pooled[j], with W of shape [out, 2 * in]
// `out` is the label count (class form) or `outputs` (values form). The forward pass returns `out` values, not
// `n * out`. Decode is the argmax label (first on a tie) or the logits as numbers.
// The `retrieve` head runs the same pool and linear step (`poolLinear`, `poolLinearWgsl`) with `out = size`.

import { GROUP, INVOCATION, WORKGROUP, workgroups } from '../kit/dispatch.ts'
import { LONG } from '../kit/long.ts'
import type { HeadForwardOp, WgslIo, WgslPass } from '../kit/ops.ts'
import type { OpPlan } from '../types.ts'
import { pool, pooledDecode, poolLinear, type PooledHead } from './cpu.ts'

export { pool, pooledDecode, poolLinear, type PooledHead }

/** Offsets of the weight matrix and the bias of a pooled or retrieve op in the parameter array. */
export function pooledTensors(op: OpPlan): { readonly weight: number; readonly bias: number } {
  const [weight, bias] = op.tensors
  if (!weight || !bias) throw new Error(`${op.spec.kind} op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { weight: weight.offset, bias: bias.offset }
}

// Two passes: pool (one invocation per channel, into `temp`), then the linear step (one invocation per output).
// The pool never overflows on finite inputs (SPEC.md section 5, `pooled` head): a channel whose largest magnitude is
// above `2^120 / n` averages relative to its max instead of trusting its float32 sum.
// A model whose buffers hold fewer than `2 * in` floats has `maxTokens` 1, where mean and max both equal the one
// token, so it gets a single linear pass that reads the input directly.
// A model for long inputs pools each channel in 64 parts, which one invocation then combines. It always sums
// scaled values, since a part cannot know what the others hold. `parts` holds each part's scaled sum, max and min.
export function poolLinearWgsl(op: OpPlan, io: WgslIo): readonly WgslPass[] {
  const { inWidth, outWidth } = op
  const { weight, bias } = pooledTensors(op)
  const header = /* wgsl */ `
const IN_WIDTH: u32 = ${inWidth}u;
const OUT: u32 = ${outWidth}u;
const WEIGHT: u32 = ${weight}u;
const BIAS: u32 = ${bias}u;

struct Params { n: u32, length: u32 }
`
  const linear: WgslPass = {
    label: `${op.spec.kind} ${op.index} linear`,
    code: /* wgsl */ `${header}
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = ${INVOCATION};
  if (o >= OUT) {
    return;
  }
  let row = id.z * 2u * IN_WIDTH;
  var z = weights[BIAS + o];
  for (var j = 0u; j < 2u * IN_WIDTH; j++) {
    z += weights[WEIGHT + o * 2u * IN_WIDTH + j] * temp[row + j];
  }
  output[id.z * OUT + o] = z;
}
`,
    dispatch: (_n, count) => workgroups(outWidth, count),
  }

  if (io.maxTokens * io.maxWidth < 2 * inWidth) {
    const single: WgslPass = {
      label: `${op.spec.kind} ${op.index} one token`,
      code: /* wgsl */ `${header}
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = ${INVOCATION};
  if (o >= OUT) {
    return;
  }
  let row = id.z * IN_WIDTH;
  var z = weights[BIAS + o];
  if (params.n > 0u) {
    for (var j = 0u; j < 2u * IN_WIDTH; j++) {
      z += weights[WEIGHT + o * 2u * IN_WIDTH + j] * input[row + j % IN_WIDTH];
    }
  }
  output[id.z * OUT + o] = z;
}
`,
      dispatch: (_n, count) => workgroups(outWidth, count),
    }
    return [single]
  }

  const poolPass: WgslPass = {
    label: `${op.spec.kind} ${op.index} pool`,
    code: /* wgsl */ `${header}
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = ${INVOCATION};
  if (i >= IN_WIDTH) {
    return;
  }
  let n = params.length;
  let first = id.z * n * IN_WIDTH + i;
  let mean = id.z * 2u * IN_WIDTH + i;
  let most = mean + IN_WIDTH;
  if (n == 0u) {
    temp[mean] = 0.0;
    temp[most] = 0.0;
    return;
  }
  let limit = 0x1p120f / f32(n);
  var sum = 0.0;
  var best = input[first];
  var t = 0u;
  for (; t < n; t++) {
    let value = input[first + t * IN_WIDTH];
    if (abs(value) > limit) { break; }
    sum += value;
    best = max(best, value);
  }
  if (t == n) {
    temp[mean] = sum / f32(n);
    temp[most] = best;
    return;
  }

  // Scale by a power of two larger than n, leaving room for rounding in the sum. ldexp is exact, where WGSL lets a
  // division be off by 2.5 ulp, which could push the clamp bound past the largest float32 once the scale is restored.
  let shift = i32(firstLeadingBit(n)) + 3;
  var scaledSum = 0.0;
  var least = input[first];
  for (var k = 0u; k < n; k++) {
    let value = input[first + k * IN_WIDTH];
    scaledSum += ldexp(value, -shift);
    least = min(least, value);
    best = max(best, value);
  }
  temp[mean] = ldexp(clamp(scaledSum / f32(n), ldexp(least, -shift), ldexp(best, -shift)), shift);
  temp[most] = best;
}
`,
    dispatch: (_n, count) => workgroups(inWidth, count),
  }
  if (io.maxTokens < LONG) return [poolPass, linear]
  const longPool: WgslPass = {
    label: poolPass.label,
    code: /* wgsl */ `${header}
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;
var<workgroup> parts: array<vec3<f32>, ${WORKGROUP}>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) part: u32) {
  let i = ${GROUP};
  if (i >= IN_WIDTH) {
    return;
  }
  let n = params.length;
  let first = id.z * n * IN_WIDTH + i;
  let mean = id.z * 2u * IN_WIDTH + i;
  let shift = i32(firstLeadingBit(max(n, 1u))) + 3;
  let chunk = (n + ${WORKGROUP - 1}u) / ${WORKGROUP}u;
  let start = min(part * chunk, n);
  let end = min(start + chunk, n);
  var scaledSum = 0.0;
  var best = select(input[first], 0.0, n == 0u);
  var least = best;
  for (var t = start; t < end; t++) {
    let value = input[first + t * IN_WIDTH];
    scaledSum += ldexp(value, -shift);
    least = min(least, value);
    best = max(best, value);
  }
  parts[part] = vec3(scaledSum, best, least);
  workgroupBarrier();
  if (part > 0u) {
    return;
  }
  for (var p = 1u; p < ${WORKGROUP}u; p++) {
    scaledSum += parts[p].x;
    best = max(best, parts[p].y);
    least = min(least, parts[p].z);
  }
  temp[mean] = ldexp(clamp(scaledSum / f32(max(n, 1u)), ldexp(least, -shift), ldexp(best, -shift)), shift);
  temp[mean + IN_WIDTH] = best;
}
`,
    dispatch: (_n, count) => workgroups(inWidth * WORKGROUP, count),
  }
  return [longPool, linear]
}

export const pooled: HeadForwardOp<PooledHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,
  decode: pooledDecode,
}
