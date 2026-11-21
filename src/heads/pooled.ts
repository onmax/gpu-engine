// `pooled` head: forward pass, WGSL template and decode.
//
// Pool, then one linear step for the whole input. Over the `n` tokens of x [n, in]:
//   pooled[i] = mean over t of x[t, i], pooled[in + i] = max over t of x[t, i]   (both 0 when n is 0)
//   logits[o] = b[o] + sum over j of W[o, j] * pooled[j], with W of shape [out, 2 * in]
// `out` is the label count (class form) or `outputs` (values form). The forward pass returns `out` values, not
// `n * out`. Decode is the argmax label (first on a tie) or the logits as numbers.
// The `retrieve` head runs the same pool and linear step (`poolLinear`, `poolLinearWgsl`) with `out = size`.

import type { HeadForwardOp, OpCache, OpInput, WgslIo, WgslPass } from '../kit/ops.ts'
import type { OpPlan, PooledClassHead, PooledValuesHead } from '../types.ts'

const WORKGROUP = 64

export type PooledHead = PooledClassHead | PooledValuesHead

/** Offsets of the weight matrix and the bias of a pooled or retrieve op in the parameter array. */
export function pooledTensors(op: OpPlan): { readonly weight: number; readonly bias: number } {
  const [weight, bias] = op.tensors
  if (!weight || !bias) throw new Error(`${op.spec.kind} op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { weight: weight.offset, bias: bias.offset }
}

/**
 * Mean then max over `n` tokens of `x` [n, inWidth]: `2 * inWidth` values, and for each channel the token that holds
 * the max (the first such token on a tie, -1 when `n` is 0). Means accumulate in doubles and are stored as float32.
 */
export function pool(
  x: ArrayLike<number>,
  n: number,
  inWidth: number,
): { readonly pooled: Float32Array; readonly argmax: Int32Array } {
  const pooled = new Float32Array(2 * inWidth)
  const argmax = new Int32Array(inWidth).fill(-1)
  if (n === 0) return { pooled, argmax }
  for (let i = 0; i < inWidth; i++) {
    let sum = 0
    let best = 0
    let max = Number.NEGATIVE_INFINITY
    for (let t = 0; t < n; t++) {
      const value = x[t * inWidth + i] ?? 0
      sum += value
      if (value > max) {
        max = value
        best = t
      }
    }
    pooled[i] = sum / n
    pooled[inWidth + i] = max
    argmax[i] = best
  }
  return { pooled, argmax }
}

/** Mean and max pool over the tokens, then `logits = W pooled + b`: `op.outWidth` values. */
export function poolLinear(op: OpPlan, w: Float32Array, x: OpInput, n: number, cache?: OpCache): Float32Array {
  const { inWidth, outWidth } = op
  const width = 2 * inWidth
  const { weight, bias } = pooledTensors(op)
  const { pooled: vector, argmax } = pool(x, n, inWidth)
  const logits = new Float32Array(outWidth)
  for (let o = 0; o < outWidth; o++) {
    const wRow = weight + o * width
    let z = w[bias + o] ?? 0
    for (let j = 0; j < width; j++) z += (w[wRow + j] ?? 0) * (vector[j] ?? 0)
    logits[o] = z
  }
  if (cache) {
    cache.set('pooled', vector)
    cache.set('argmax', argmax)
  }
  return logits
}

// Two passes: pool (one invocation per channel, into `temp`), then the linear step (one invocation per output).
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

struct Params { n: u32 }
`
  const linear: WgslPass = {
    label: `${op.spec.kind} ${op.index} linear`,
    code: /* wgsl */ `${header}
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let o = id.x;
  if (o >= OUT) {
    return;
  }
  var z = weights[BIAS + o];
  for (var j = 0u; j < 2u * IN_WIDTH; j++) {
    z += weights[WEIGHT + o * 2u * IN_WIDTH + j] * temp[j];
  }
  output[o] = z;
}
`,
    dispatch: () => [Math.ceil(outWidth / WORKGROUP), 1, 1],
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

  const poolPass: WgslPass = {
    label: `${op.spec.kind} ${op.index} pool`,
    code: /* wgsl */ `${header}
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= IN_WIDTH) {
    return;
  }
  let n = params.n;
  if (n == 0u) {
    temp[i] = 0.0;
    temp[IN_WIDTH + i] = 0.0;
    return;
  }
  var sum = 0.0;
  var best = input[i];
  for (var t = 0u; t < n; t++) {
    let value = input[t * IN_WIDTH + i];
    sum += value;
    best = max(best, value);
  }
  temp[i] = sum / f32(n);
  temp[IN_WIDTH + i] = best;
}
`,
    dispatch: () => [Math.ceil(inWidth / WORKGROUP), 1, 1],
  }
  return [poolPass, linear]
}

export const pooled: HeadForwardOp<PooledHead> = {
  forward: poolLinear,
  wgsl: poolLinearWgsl,

  decode(head, logits) {
    if ('outputs' in head) {
      if (logits.length < head.outputs) throw new RangeError(`expected ${head.outputs} logits, got ${logits.length}`)
      return Array.from(logits.subarray(0, head.outputs))
    }
    const width = head.labels.length
    if (logits.length < width) throw new RangeError(`expected ${width} logits, got ${logits.length}`)
    let best = 0
    for (let l = 1; l < width; l++) if ((logits[l] ?? 0) > (logits[best] ?? 0)) best = l
    return head.labels[best] ?? ''
  },
}
