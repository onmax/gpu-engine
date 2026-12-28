// `pooled` head: forward pass, WGSL template and decode.
//
// Pool, then one linear step for the whole input. Over the `n` tokens of x [n, in]:
//   pooled[i] = mean over t of x[t, i], pooled[in + i] = max over t of x[t, i]   (both 0 when n is 0)
//   logits[o] = b[o] + sum over j of W[o, j] * pooled[j], with W of shape [out, 2 * in]
// `out` is the label count (class form) or `outputs` (values form). The forward pass returns `out` values, not
// `n * out`. Decode is the argmax label (first on a tie) or the logits as numbers.
// The `retrieve` head runs the same pool and linear step (`poolLinear`, `poolLinearWgsl`) with `out = size`.

import { INVOCATION, WORKGROUP, MAX_WORKGROUPS, workgroups } from '../kit/dispatch.ts'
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

// Two passes: pool (32 lanes per channel, into `temp`), then the linear step (one invocation per output).
// The pool never overflows on finite inputs (SPEC.md section 5, `pooled` head): a channel whose largest magnitude is
// above `2^120 / n` is summed again at a smaller scale.
// A model whose buffers hold fewer than `2 * in` floats has `maxTokens` 1, where mean and max both equal the one
// token, so it gets a single linear pass that reads the input directly.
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
var<workgroup> sh: array<vec3<f32>, 256>;
@compute @workgroup_size(8, 32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let base = (wid.y * ${MAX_WORKGROUPS}u + wid.x) * 8u;
  let n = params.length;
  let slot = lid.y * 8u + lid.x;
  if (base >= IN_WIDTH) { return; }
  let i = base + lid.x;
  let ok = i < IN_WIDTH;
  let mean = wid.z * 2u * IN_WIDTH + i;
  let count = f32(max(n, 1u));
  let first = wid.z * n * IN_WIDTH + i;
  let limit = 0x1p120f / count;
  var sum = 0.0;
  var best = 0.0;
  var huge = 0.0;
  if (ok && n > 0u) {
    best = input[first];
    for (var t = lid.y; t < n; t += 32u) {
      let value = input[first + t * IN_WIDTH];
      if (abs(value) > limit) { huge = 1.0; }
      else { sum += value; }
      best = max(best, value);
    }
  }
  sh[slot] = vec3(sum, best, huge);
  workgroupBarrier();
  for (var d = 16u; d > 0u; d >>= 1u) {
    if (lid.y < d) {
      let o = sh[slot + d * 8u];
      sum += o.x;
      best = max(best, o.y);
      huge = max(huge, o.z);
      sh[slot] = vec3(sum, best, huge);
    }
    workgroupBarrier();
  }
  if (!ok || lid.y > 0u) { return; }
  temp[mean + IN_WIDTH] = best;
  if (huge == 0.0) {
    temp[mean] = sum / count;
    return;
  }
  let shift = i32(firstLeadingBit(n)) + 3;
  var scaledSum = 0.0;
  var least = input[first];
  for (var k = 0u; k < n; k++) {
    let value = input[first + k * IN_WIDTH];
    scaledSum += ldexp(value, -shift);
    least = min(least, value);
  }
  temp[mean] = ldexp(clamp(scaledSum / f32(n), ldexp(least, -shift), ldexp(best, -shift)), shift);
}
`,
    dispatch: (_n, count) => workgroups(inWidth, count, 8),
  }
  return [poolPass, linear]
}

export const pooled: HeadForwardOp<PooledHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,
  decode: pooledDecode,
}
