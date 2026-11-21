// `dense` layer: plan, forward pass and WGSL template. The reference op for the contract in src/kit/ops.ts.
//
// y[t, o] = act(b[o] + sum over i of W[o, i] * x[t, i]), with W of shape [size, inWidth].

import type { ForwardOp, WgslPass } from '../kit/ops.ts'
import type { Activation, DenseLayer, OpPlan } from '../types.ts'

const WORKGROUP = 64

function activate(activation: Activation, z: number): number {
  if (activation === 'relu') return z > 0 ? z : 0
  if (activation === 'tanh') return Math.tanh(z)
  return z
}

/** WGSL for each activation. `tanh` is clamped: tanh(15) rounds to 1 in float32, and large inputs overflow some drivers. */
const wgslActivation: Readonly<Record<Activation, string>> = {
  relu: 'max(z, 0.0)',
  tanh: 'tanh(clamp(z, -15.0, 15.0))',
  none: 'z',
}

/** Offsets of the weight matrix and the bias in the parameter array. */
export function denseTensors(op: OpPlan<DenseLayer>): { readonly weight: number; readonly bias: number } {
  const [weight, bias] = op.tensors
  if (!weight || !bias) throw new Error(`dense op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { weight: weight.offset, bias: bias.offset }
}

export const dense: ForwardOp<DenseLayer> = {
  plan(spec, inWidth) {
    return {
      outWidth: spec.size,
      tensors: [
        { name: 'weight', shape: [spec.size, inWidth] },
        { name: 'bias', shape: [spec.size] },
      ],
      macs: spec.size * inWidth,
    }
  },

  forward(op, w, x, n, cache) {
    const { inWidth, outWidth } = op
    const { activation } = op.spec
    const { weight, bias } = denseTensors(op)
    const y = new Float32Array(n * outWidth)
    for (let t = 0; t < n; t++) {
      const xRow = t * inWidth
      for (let o = 0; o < outWidth; o++) {
        const wRow = weight + o * inWidth
        let z = w[bias + o] ?? 0
        for (let i = 0; i < inWidth; i++) z += (w[wRow + i] ?? 0) * (x[xRow + i] ?? 0)
        y[t * outWidth + o] = activate(activation, z)
      }
    }
    if (cache) {
      cache.set('x', x)
      cache.set('y', y)
    }
    return y
  },

  wgsl(op) {
    const { inWidth, outWidth } = op
    const { weight, bias } = denseTensors(op)
    const code = /* wgsl */ `
const IN_WIDTH: u32 = ${inWidth}u;
const OUT_WIDTH: u32 = ${outWidth}u;
const WEIGHT: u32 = ${weight}u;
const BIAS: u32 = ${bias}u;

struct Params { n: u32 }

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.n * OUT_WIDTH) {
    return;
  }
  let t = index / OUT_WIDTH;
  let o = index % OUT_WIDTH;
  var z = weights[BIAS + o];
  for (var i = 0u; i < IN_WIDTH; i++) {
    z += weights[WEIGHT + o * IN_WIDTH + i] * input[t * IN_WIDTH + i];
  }
  output[index] = ${wgslActivation[op.spec.activation]};
}
`
    const pass: WgslPass = {
      label: `dense ${op.index}`,
      code,
      dispatch: (n) => [Math.ceil((n * outWidth) / WORKGROUP), 1, 1],
    }
    return [pass]
  },
}
