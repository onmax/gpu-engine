// `conv` layer: forward pass and WGSL template.
//
// Depthwise: each channel has its own kernel. With h = (taps - 1) / 2,
// y[t, i] = tanh(b[i] + sum over j of kernel[j, i] * x[t + j - h, i]), where tokens outside 0..n-1 read as zero.

import { INVOCATION, WORKGROUP, workgroups } from '../kit/dispatch.ts'
import type { ForwardOp, WgslPass } from '../kit/ops.ts'
import type { ConvLayer, OpPlan } from '../types.ts'
import { convForward } from './cpu.ts'

export { convForward }

/** Offsets of the kernel and the bias in the parameter array. */
export function convTensors(op: OpPlan<ConvLayer>): { readonly kernel: number; readonly bias: number } {
  const [kernel, bias] = op.tensors
  if (!kernel || !bias) throw new Error(`conv op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { kernel: kernel.offset, bias: bias.offset }
}

export const conv: ForwardOp<ConvLayer> = {
  forward: convForward,

  wgsl(op) {
    const width = op.inWidth
    const { taps } = op.spec
    const { kernel, bias } = convTensors(op)
    // tanh is clamped as in dense: tanh(15) rounds to 1 in float32, and large inputs overflow some drivers.
    const code = /* wgsl */ `
const WIDTH: u32 = ${width}u;
const TAPS: u32 = ${taps}u;
const HALF: i32 = ${(taps - 1) / 2};
const KERNEL: u32 = ${kernel}u;
const BIAS: u32 = ${bias}u;

struct Params { n: u32, length: u32 }

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = ${INVOCATION};
  if (index >= params.n * WIDTH) {
    return;
  }
  let t = i32(index / WIDTH);
  let i = index % WIDTH;
  var z = weights[BIAS + i];
  let length = i32(params.length);
  let first = t - t % length;
  for (var j = 0u; j < TAPS; j++) {
    let source = t + i32(j) - HALF;
    if (source >= first && source < first + length) {
      z += weights[KERNEL + j * WIDTH + i] * input[u32(source) * WIDTH + i];
    }
  }
  output[index] = tanh(clamp(z, -15.0, 15.0));
}
`
    const pass: WgslPass = {
      label: `conv ${op.index}`,
      code,
      dispatch: (n) => workgroups(n * width),
    }
    return [pass]
  },
}
