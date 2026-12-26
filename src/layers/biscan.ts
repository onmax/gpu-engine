// `biScan` layer: forward pass and WGSL template.
//
// Per direction and channel d, with state starting at 0 before the first token of that direction:
//   gate[t] = sigmoid(bg[d] + sum over i of Wg[d, i] * x[t, i])
//   cand[t] = (1 - gate[t]) * tanh(bc[d] + sum over i of Wc[d, i] * x[t, i])
//   state[t] = gate[t] * state[t - 1] + cand[t]
// The forward direction runs t = 0 to n - 1, the backward direction t = n - 1 to 0.
// y[t, d] is the forward state, y[t, size + d] the backward state.

import { GROUP, INVOCATION, WORKGROUP, workgroups } from '../kit/dispatch.ts'
import { LONG, productWgsl } from '../kit/long.ts'
import type { ForwardOp, WgslPass } from '../kit/ops.ts'
import type { BiScanLayer, OpPlan } from '../types.ts'
import { biScanForward } from './cpu.ts'

export { biScanForward }

/** Offsets of one direction's four tensors in the parameter array. */
export interface ScanDirection {
  readonly gateWeight: number
  readonly gateBias: number
  readonly candidateWeight: number
  readonly candidateBias: number
}

/** The forward direction's tensors, then the backward direction's (SPEC.md section 5, Tensors). */
export function biScanTensors(op: OpPlan<BiScanLayer>): readonly [ScanDirection, ScanDirection] {
  if (op.tensors.length !== 8) throw new Error(`biScan op ${op.index} has ${op.tensors.length} tensors, expected 8`)
  const direction = (first: number): ScanDirection => {
    const [gateWeight, gateBias, candidateWeight, candidateBias] = op.tensors
      .slice(first, first + 4)
      .map((tensor) => tensor.offset)
    return {
      gateWeight: gateWeight ?? 0,
      gateBias: gateBias ?? 0,
      candidateWeight: candidateWeight ?? 0,
      candidateBias: candidateBias ?? 0,
    }
  }
  return [direction(0), direction(4)]
}

/** Token visited at `step` of a scan over `n` tokens: left to right for direction 0, right to left for 1. */
export function scanToken(direction: number, step: number, n: number): number {
  return direction === 0 ? step : n - 1 - step
}

/** One direction's tensor offsets as a WGSL constant: gate weight, gate bias, candidate weight, candidate bias. */
const wgslOffsets = (tensors: ScanDirection): string =>
  `array<u32, 4>(${tensors.gateWeight}u, ${tensors.gateBias}u, ${tensors.candidateWeight}u, ${tensors.candidateBias}u)`

export const biScan: ForwardOp<BiScanLayer> = {
  forward: biScanForward,

  // Two passes: project (one invocation per token and output channel: the gate and the tanh, which need no other
  // token), then scan (one invocation per output channel: the recurrence over those values). Gates and candidates
  // take `2 * outWidth` floats per token and `temp` is only sure to hold `outWidth`, so gates go to `output`, where the
  // scan replaces each gate it has read with the state. Dispatches of one compute pass run as if in order, so the scan
  // sees every projected value.
  // A model for long inputs runs the same two steps faster: the project pass on vectors when the widths allow it, and
  // the scan in 64 parts per channel. The recurrence is linear, so a part's end state is its end state from 0 plus the
  // product of its gates times the state before it.
  wgsl(op, io) {
    const { inWidth, outWidth } = op
    const size = op.spec.size
    const [forwardTensors, backwardTensors] = biScanTensors(op)
    const project: WgslPass = {
      label: `biScan ${op.index} project`,
      code: /* wgsl */ `
const IN_WIDTH: u32 = ${inWidth}u;
const OUT_WIDTH: u32 = ${outWidth}u;
const SIZE: u32 = ${size}u;
// Per direction: gate weight, gate bias, candidate weight, candidate bias.
const FORWARD: array<u32, 4> = ${wgslOffsets(forwardTensors)};
const BACKWARD: array<u32, 4> = ${wgslOffsets(backwardTensors)};

struct Params { n: u32 }

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = ${INVOCATION};
  if (index >= params.n * OUT_WIDTH) {
    return;
  }
  let t = index / OUT_WIDTH;
  let channel = index % OUT_WIDTH;
  let d = channel % SIZE;
  var tensors = FORWARD;
  if (channel >= SIZE) {
    tensors = BACKWARD;
  }
  let gateRow = tensors[0] + d * IN_WIDTH;
  let candidateRow = tensors[2] + d * IN_WIDTH;
  var zGate = weights[tensors[1] + d];
  var zCandidate = weights[tensors[3] + d];
  for (var i = 0u; i < IN_WIDTH; i++) {
    let value = input[t * IN_WIDTH + i];
    zGate += weights[gateRow + i] * value;
    zCandidate += weights[candidateRow + i] * value;
  }
  output[index] = 1.0 / (1.0 + exp(-clamp(zGate, -30.0, 30.0)));
  temp[index] = tanh(clamp(zCandidate, -15.0, 15.0));
}
`,
      dispatch: (n) => workgroups(n * outWidth),
    }
    const scan: WgslPass = {
      label: `biScan ${op.index} scan`,
      code: /* wgsl */ `
const OUT_WIDTH: u32 = ${outWidth}u;
const SIZE: u32 = ${size}u;

struct Params { n: u32, length: u32 }

@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let channel = ${INVOCATION};
  if (channel >= OUT_WIDTH) {
    return;
  }
  let n = params.length;
  let first = id.z * n;
  var state = 0.0;
  for (var step = 0u; step < n; step++) {
    var t = step;
    if (channel >= SIZE) {
      t = n - 1u - step;
    }
    let at = (first + t) * OUT_WIDTH + channel;
    let gate = output[at];
    state = gate * state + (1.0 - gate) * temp[at];
    output[at] = state;
  }
}
`,
      dispatch: (_n, count) => workgroups(outWidth, count),
    }
    if (io.maxTokens < LONG) return [project, scan]
    const store = `let at = t * ${outWidth / 4}u + m / 2u * ${size / 4}u + q;
    if (m % 2u == 0u) {
      output[at] = 1.0 / (1.0 + exp(-clamp(z, vec4(-30.0), vec4(30.0))));
    } else {
      temp[at] = tanh(clamp(z, vec4(-15.0), vec4(15.0)));
    }`
    // `parts` holds the product of each part's gates and its end state from 0.
    const longScan: WgslPass = {
      label: scan.label,
      code: /* wgsl */ `
const OUT_WIDTH: u32 = ${outWidth}u;

struct Params { n: u32, length: u32 }

@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp: array<f32>;
var<workgroup> parts: array<vec2<f32>, ${WORKGROUP}>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) part: u32) {
  let channel = ${GROUP};
  if (channel >= OUT_WIDTH) {
    return;
  }
  let n = params.length;
  let chunk = (n + ${WORKGROUP - 1}u) / ${WORKGROUP}u;
  let start = min(part * chunk, n);
  let end = min(start + chunk, n);
  let backward = channel >= ${size}u;
  let first = id.z * n;
  var sums = vec2(1.0, 0.0);
  for (var step = start; step < end; step++) {
    let at = (first + select(step, n - 1u - step, backward)) * OUT_WIDTH + channel;
    let gate = output[at];
    sums = gate * sums + vec2(0.0, (1.0 - gate) * temp[at]);
  }
  parts[part] = sums;
  workgroupBarrier();
  var state = 0.0;
  if (start < end) {
    for (var p = 0u; p < part; p++) {
      state = parts[p].x * state + parts[p].y;
    }
  }
  for (var step = start; step < end; step++) {
    let at = (first + select(step, n - 1u - step, backward)) * OUT_WIDTH + channel;
    let gate = output[at];
    state = gate * state + (1.0 - gate) * temp[at];
    output[at] = state;
  }
}
`,
      dispatch: (_n, count) => workgroups(outWidth * WORKGROUP, count),
    }
    // The four matrices lie in the order of `biScanTensors`: gate and candidate of each direction, each with its bias.
    const product = productWgsl(project.label, io, [inWidth, size, forwardTensors.gateWeight, 4], store)
    return [product ?? project, longScan]
  },
}
