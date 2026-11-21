// `tag` head: forward pass, WGSL template and decode.
//
// logits[t, l] = b[l] + sum over i of W[l, i] * x[t, i], with W of shape [labels, inWidth]. Decode is the argmax per
// token; softmax stays on the CPU and only the training loss uses it.

import type { HeadForwardOp, WgslPass } from '../kit/ops.ts'
import type { OpPlan, TagHead } from '../types.ts'

const WORKGROUP = 64

/** Offsets of the weight matrix and the bias in the parameter array. */
export function tagTensors(op: OpPlan<TagHead>): { readonly weight: number; readonly bias: number } {
  const [weight, bias] = op.tensors
  if (!weight || !bias) throw new Error(`tag op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  return { weight: weight.offset, bias: bias.offset }
}

export const tag: HeadForwardOp<TagHead> = {
  forward(op, w, x, n, cache) {
    const { inWidth, outWidth } = op
    const { weight, bias } = tagTensors(op)
    const logits = new Float32Array(n * outWidth)
    for (let t = 0; t < n; t++) {
      const xRow = t * inWidth
      for (let l = 0; l < outWidth; l++) {
        const wRow = weight + l * inWidth
        let z = w[bias + l] ?? 0
        for (let i = 0; i < inWidth; i++) z += (w[wRow + i] ?? 0) * (x[xRow + i] ?? 0)
        logits[t * outWidth + l] = z
      }
    }
    if (cache) cache.set('x', x)
    return logits
  },

  wgsl(op) {
    const { inWidth, outWidth } = op
    const { weight, bias } = tagTensors(op)
    const code = /* wgsl */ `
const IN_WIDTH: u32 = ${inWidth}u;
const LABELS: u32 = ${outWidth}u;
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
  if (index >= params.n * LABELS) {
    return;
  }
  let t = index / LABELS;
  let l = index % LABELS;
  var z = weights[BIAS + l];
  for (var i = 0u; i < IN_WIDTH; i++) {
    z += weights[WEIGHT + l * IN_WIDTH + i] * input[t * IN_WIDTH + i];
  }
  output[index] = z;
}
`
    const pass: WgslPass = {
      label: `tag ${op.index}`,
      code,
      dispatch: (n) => [Math.ceil((n * outWidth) / WORKGROUP), 1, 1],
    }
    return [pass]
  },

  decode(head, logits, n) {
    const labels = head.labels
    const width = labels.length
    if (logits.length < n * width) throw new RangeError(`expected ${n * width} logits, got ${logits.length}`)
    const tags: string[] = []
    for (let t = 0; t < n; t++) {
      let best = 0
      for (let l = 1; l < width; l++) if ((logits[t * width + l] ?? 0) > (logits[t * width + best] ?? 0)) best = l
      tags.push(labels[best] ?? '')
    }
    return tags
  },
}
