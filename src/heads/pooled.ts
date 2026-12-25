// `pooled` head: forward pass, WGSL template and decode.
//
// Pool, then one linear step for the whole input. Over the `n` tokens of x [n, in]:
//   pooled[i] = mean over t of x[t, i], pooled[in + i] = max over t of x[t, i]   (both 0 when n is 0)
//   logits[o] = b[o] + sum over j of W[o, j] * pooled[j], with W of shape [out, 2 * in]
// `out` is the label count (class form) or `outputs` (values form). The forward pass returns `out` values, not
// `n * out`. Decode is the argmax label (first on a tie) or the logits as numbers.
// The `retrieve` head runs the same pool and linear step (`poolLinear`, `poolLinearWgsl`) with `out = size`.

import { BATCH_PARAMS } from '../kit/batch.ts'
import type { HeadForwardOp, WgslIo, WgslPass } from '../kit/ops.ts'
import type { OpPlan } from '../types.ts'
import { pool, pooledDecode, poolLinear, type PooledHead } from './cpu.ts'

export { pool, pooledDecode, poolLinear, type PooledHead }

const WORKGROUP = 64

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
export function poolLinearWgsl(op: OpPlan, io: WgslIo): readonly WgslPass[] {
  const { inWidth, outWidth } = op
  const { weight, bias } = pooledTensors(op)
  const header = (batch: boolean) => /* wgsl */ `
const IN_WIDTH: u32 = ${inWidth}u;
const OUT: u32 = ${outWidth}u;
const WEIGHT: u32 = ${weight}u;
const BIAS: u32 = ${bias}u;

${batch ? BATCH_PARAMS : 'struct Params { n: u32 }'}
`
  const linearModule = (batch: boolean) => /* wgsl */ `${header(batch)}
@group(0) @binding(0) var<storage, read> weights: array<f32>;
${batch ? '@group(0) @binding(1) var<uniform> params: Params;\n' : ''}@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = ${batch ? 'id.x % OUT' : 'id.x'};
  if (${batch ? 'id.x >= params.count * OUT' : 'o >= OUT'}) {
    return;
  }
  var z = weights[BIAS + o];
  for (var j = 0u; j < 2u * IN_WIDTH; j++) {
    z += weights[WEIGHT + o * 2u * IN_WIDTH + j] * temp[${batch ? 'id.x / OUT * 2u * IN_WIDTH + j' : 'j'}];
  }
  output[${batch ? 'id.x' : 'o'}] = z;
}
`
  const linear: WgslPass = {
    label: `${op.spec.kind} ${op.index} linear`,
    code: linearModule(false),
    dispatch: () => [Math.ceil(outWidth / WORKGROUP), 1, 1],
    batch: {
      code: linearModule(true),
      dispatch: (_n, count) => [Math.ceil((count * outWidth) / WORKGROUP), 1, 1],
    },
  }

  if (io.maxTokens * io.maxWidth < 2 * inWidth) {
    const single: WgslPass = {
      label: `${op.spec.kind} ${op.index} one token`,
      code: /* wgsl */ `${header(false)}
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = id.x;
  if (o >= OUT) {
    return;
  }
  var z = weights[BIAS + o];
  if (params.n > 0u) {
    for (var j = 0u; j < 2u * IN_WIDTH; j++) {
      z += weights[WEIGHT + o * 2u * IN_WIDTH + j] * input[j % IN_WIDTH];
    }
  }
  output[o] = z;
}
`,
      dispatch: () => [Math.ceil(outWidth / WORKGROUP), 1, 1],
    }
    return [single]
  }

  // Where a channel starts in the input and in `temp`: a batch holds one run after another.
  const poolModule = (
    batch: boolean,
    first = batch ? 'first' : 'i',
    to = batch ? 'to' : 'i',
  ) => /* wgsl */ `${header(batch)}
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = ${batch ? 'id.x % IN_WIDTH' : 'id.x'};
  if (${batch ? 'id.x >= params.count * IN_WIDTH' : 'i >= IN_WIDTH'}) {
    return;
  }
  let n = params.${batch ? 'length' : 'n'};${batch ? '\n  let run = id.x / IN_WIDTH;\n  let first = run * n * IN_WIDTH + i;\n  let to = run * 2u * IN_WIDTH + i;' : ''}
  if (n == 0u) {
    temp[${to}] = 0.0;
    temp[IN_WIDTH + ${to}] = 0.0;
    return;
  }
  let limit = 0x1p120f / f32(n);
  var sum = 0.0;
  var best = input[${first}];
  var t = 0u;
  for (; t < n; t++) {
    let value = input[t * IN_WIDTH + ${first}];
    if (abs(value) > limit) { break; }
    sum += value;
    best = max(best, value);
  }
  if (t == n) {
    temp[${to}] = sum / f32(n);
    temp[IN_WIDTH + ${to}] = best;
    return;
  }

  // Scale by a power of two larger than n, leaving room for rounding in the sum. ldexp is exact, where WGSL lets a
  // division be off by 2.5 ulp, which could push the clamp bound past the largest float32 once the scale is restored.
  let shift = i32(firstLeadingBit(n)) + 3;
  var scaledSum = 0.0;
  var least = input[${first}];
  for (var k = 0u; k < n; k++) {
    let value = input[k * IN_WIDTH + ${first}];
    scaledSum += ldexp(value, -shift);
    least = min(least, value);
    best = max(best, value);
  }
  temp[${to}] = ldexp(clamp(scaledSum / f32(n), ldexp(least, -shift), ldexp(best, -shift)), shift);
  temp[IN_WIDTH + ${to}] = best;
}
`
  const poolPass: WgslPass = {
    label: `${op.spec.kind} ${op.index} pool`,
    code: poolModule(false),
    dispatch: () => [Math.ceil(inWidth / WORKGROUP), 1, 1],
    batch: {
      code: poolModule(true),
      dispatch: (_n, count) => [Math.ceil((count * inWidth) / WORKGROUP), 1, 1],
    },
  }
  return [poolPass, linear]
}

export const pooled: HeadForwardOp<PooledHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,
  decode: pooledDecode,
}
