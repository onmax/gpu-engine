import type { Activation, DenseLayer, OpPlan, TagHead } from '../types.ts'
import { INVOCATION, WORKGROUP, workgroups } from './dispatch.ts'
import { productWgsl } from './long.ts'
import type { WgslIo, WgslPass } from './ops.ts'

/** WGSL for each activation. `tanh` is clamped: tanh(15) rounds to 1 in float32, and large inputs overflow some drivers. */
const wgslActivation: Readonly<Record<Activation, string>> = {
  relu: 'max(z, 0.0)',
  tanh: 'tanh(clamp(z, -15.0, 15.0))',
  none: 'z',
}

/** Offsets of the weight matrix and the bias in the parameter array. */
export function projectionTensors(op: OpPlan<DenseLayer | TagHead>): {
  readonly weight: number
  readonly bias: number
} {
  const [weight, bias] = op.tensors
  if (!weight || !bias) throw new Error(`${op.spec.kind} op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { weight: weight.offset, bias: bias.offset }
}

/** Both ops project each token with W x + b. Tag logits have no activation. */
export function projectionWgsl(op: OpPlan<DenseLayer | TagHead>, io: WgslIo): readonly WgslPass[] {
  const activation = op.spec.kind === 'dense' ? op.spec.activation : 'none'
  const { inWidth, outWidth } = op
  const { weight, bias } = projectionTensors(op)
  const label = `${op.spec.kind} ${op.index}`
  // The same expression on a vector: `clamp` and `max` take no mix of vectors and scalars.
  const quad = wgslActivation[activation].replaceAll(/-?\d+\.0/g, 'vec4($&)')
  const store = `output[t * ${outWidth / 4}u + q] = ${quad};`
  const product = productWgsl(label, io, [inWidth, outWidth, weight, 1], store)
  if (product) return [product]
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
  let index = ${INVOCATION};
  if (index >= params.n * OUT_WIDTH) {
    return;
  }
  let t = index / OUT_WIDTH;
  let o = index % OUT_WIDTH;
  var z = weights[BIAS + o];
  for (var i = 0u; i < IN_WIDTH; i++) {
    z += weights[WEIGHT + o * IN_WIDTH + i] * input[t * IN_WIDTH + i];
  }
  output[index] = ${wgslActivation[activation]};
}
`
  const pass: WgslPass = {
    label,
    code,
    dispatch: (n) => workgroups(n * outWidth),
  }
  return [pass]
}
