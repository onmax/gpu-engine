// `conv` layer: forward pass and WGSL template.
//
// Depthwise: each channel has its own kernel. With h = (taps - 1) / 2,
// y[t, i] = tanh(b[i] + sum over j of kernel[j, i] * x[t + j - h, i]), where tokens outside 0..n-1 read as zero.

import type { ForwardOp, WgslPass } from '../kit/ops.ts'
import type { ConvLayer, OpPlan } from '../types.ts'

const WORKGROUP = 64

/** Offsets of the kernel and the bias in the parameter array. */
export function convTensors(op: OpPlan<ConvLayer>): { readonly kernel: number; readonly bias: number } {
  const [kernel, bias] = op.tensors
  if (!kernel || !bias) throw new Error(`conv op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { kernel: kernel.offset, bias: bias.offset }
}

export const conv: ForwardOp<ConvLayer> = {
  forward(op, w, x, n, cache) {
    const width = op.inWidth
    const { taps } = op.spec
    const half = (taps - 1) / 2
    const { kernel, bias } = convTensors(op)
    const y = new Float32Array(n * width)
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < width; i++) {
        let z = w[bias + i] ?? 0
        for (let j = 0; j < taps; j++) {
          const source = t + j - half
          if (source >= 0 && source < n) z += (w[kernel + j * width + i] ?? 0) * (x[source * width + i] ?? 0)
        }
        y[t * width + i] = Math.tanh(z)
      }
    }
    if (cache) {
      cache.set('x', x)
      cache.set('y', y)
    }
    return y
  },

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

struct Params { n: u32 }

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.n * WIDTH) {
    return;
  }
  let t = i32(index / WIDTH);
  let i = index % WIDTH;
  var z = weights[BIAS + i];
  for (var j = 0u; j < TAPS; j++) {
    let source = t + i32(j) - HALF;
    if (source >= 0 && source < i32(params.n)) {
      z += weights[KERNEL + j * WIDTH + i] * input[u32(source) * WIDTH + i];
    }
  }
  output[index] = tanh(clamp(z, -15.0, 15.0));
}
`
    const pass: WgslPass = {
      label: `conv ${op.index}`,
      code,
      dispatch: (n) => [Math.ceil((n * width) / WORKGROUP), 1, 1],
    }
    return [pass]
  },
}
