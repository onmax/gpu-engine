// `biScan` layer: forward pass and WGSL template.
//
// Per direction and channel d, with state starting at 0 before the first token of that direction:
//   gate[t] = sigmoid(bg[d] + sum over i of Wg[d, i] * x[t, i])
//   cand[t] = (1 - gate[t]) * tanh(bc[d] + sum over i of Wc[d, i] * x[t, i])
//   state[t] = gate[t] * state[t - 1] + cand[t]
// The forward direction runs t = 0 to n - 1, the backward direction t = n - 1 to 0.
// y[t, d] is the forward state, y[t, size + d] the backward state.

import { INVOCATION, WORKGROUP, MAX_WORKGROUPS, workgroups } from '../kit/dispatch.ts'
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

  // The scan replaces gates in output only after every lane has read its overlap. Each step is monotone
  // in the previous state (gate in [0, 1]). If both bounds converge, the incoming state is independent
  // of earlier tokens. Otherwise lane zero scans the whole channel in order, even for near-unit gates.
  wgsl(op) {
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
var<workgroup> serial: array<atomic<u32>, 8>;

@compute @workgroup_size(8, 32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let base = (wid.y * ${MAX_WORKGROUPS}u + wid.x) * 8u;
  let n = params.length;
  let chunk = select((n + 31u) / 32u, n, n <= 128u);
  let start = min(lid.y * chunk, n);
  var end = min(start + chunk, n);

  if (base >= OUT_WIDTH || n == 0u) { return; }
  let channel = base + lid.x;
  let ok = channel < OUT_WIDTH;
  let backward = channel >= SIZE;
  let first = wid.z * n;
  var bounds = vec2(-2.0, 2.0);
  if (ok && start > 0u && start < end) {
    for (var step = max(start, 128u) - 128u; step < start; step++) {
      let at = (first + select(step, n - 1u - step, backward)) * OUT_WIDTH + channel;
      let gate = output[at];
      bounds = gate * bounds + (1.0 - gate) * temp[at];
    }
    if (bounds.x != bounds.y) { atomicStore(&serial[lid.x], 1u); }
  }
  storageBarrier();
  workgroupBarrier();
  if (!ok) { return; }
  if (atomicLoad(&serial[lid.x]) != 0u) {
    if (lid.y != 0u) { return; }
    end = n;
  }
  var state = select(bounds.x, 0.0, start == 0u);
  for (var step = start; step < end; step++) {
    let at = (first + select(step, n - 1u - step, backward)) * OUT_WIDTH + channel;
    let gate = output[at];
    state = gate * state + (1.0 - gate) * temp[at];
    output[at] = state;
  }
}
`,
      dispatch: (_n, count) => workgroups(outWidth, count, 8),
    }
    return [project, scan]
  },
}
