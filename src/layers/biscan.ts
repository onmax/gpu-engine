// `biScan` layer: forward pass and WGSL template.
//
// Per direction and channel d, with state starting at 0 before the first token of that direction:
//   gate[t] = sigmoid(bg[d] + sum over i of Wg[d, i] * x[t, i])
//   cand[t] = (1 - gate[t]) * tanh(bc[d] + sum over i of Wc[d, i] * x[t, i])
//   state[t] = gate[t] * state[t - 1] + cand[t]
// The forward direction runs t = 0 to n - 1, the backward direction t = n - 1 to 0.
// y[t, d] is the forward state, y[t, size + d] the backward state.

import type { ForwardOp, WgslPass } from '../kit/ops.ts'
import type { BiScanLayer, OpPlan } from '../types.ts'

const WORKGROUP = 64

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

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z))

/** One direction's tensor offsets as a WGSL constant: gate weight, gate bias, candidate weight, candidate bias. */
const wgslOffsets = (tensors: ScanDirection): string =>
  `array<u32, 4>(${tensors.gateWeight}u, ${tensors.gateBias}u, ${tensors.candidateWeight}u, ${tensors.candidateBias}u)`

export const biScan: ForwardOp<BiScanLayer> = {
  forward(op, w, x, n, cache) {
    const { inWidth, outWidth } = op
    const size = op.spec.size
    const directions = biScanTensors(op)
    // gate and tanh keep the per-step values the backward pass needs, laid out like the output.
    const gate = new Float32Array(n * outWidth)
    const squashed = new Float32Array(n * outWidth)
    const y = new Float32Array(n * outWidth)
    for (const [direction, tensors] of directions.entries()) {
      const column = direction * size
      for (let d = 0; d < size; d++) {
        const gateRow = tensors.gateWeight + d * inWidth
        const candidateRow = tensors.candidateWeight + d * inWidth
        let state = 0
        for (let step = 0; step < n; step++) {
          const t = scanToken(direction, step, n)
          const xRow = t * inWidth
          let zGate = w[tensors.gateBias + d] ?? 0
          let zCandidate = w[tensors.candidateBias + d] ?? 0
          for (let i = 0; i < inWidth; i++) {
            const value = x[xRow + i] ?? 0
            zGate += (w[gateRow + i] ?? 0) * value
            zCandidate += (w[candidateRow + i] ?? 0) * value
          }
          const k = t * outWidth + column + d
          gate[k] = sigmoid(zGate)
          squashed[k] = Math.tanh(zCandidate)
          const g = gate[k] ?? 0
          y[k] = g * state + (1 - g) * (squashed[k] ?? 0)
          state = y[k] ?? 0
        }
      }
    }
    if (cache) {
      cache.set('x', x)
      cache.set('gate', gate)
      cache.set('tanh', squashed)
      cache.set('y', y)
    }
    return y
  },

  wgsl(op) {
    const { inWidth, outWidth } = op
    const size = op.spec.size
    const [forwardTensors, backwardTensors] = biScanTensors(op)
    const code = /* wgsl */ `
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

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= 2u * SIZE) {
    return;
  }
  let direction = index / SIZE;
  let d = index % SIZE;
  var tensors = FORWARD;
  if (direction == 1u) {
    tensors = BACKWARD;
  }
  let gateRow = tensors[0] + d * IN_WIDTH;
  let candidateRow = tensors[2] + d * IN_WIDTH;
  let n = params.n;
  var state = 0.0;
  for (var step = 0u; step < n; step++) {
    var t = step;
    if (direction == 1u) {
      t = n - 1u - step;
    }
    var zGate = weights[tensors[1] + d];
    var zCandidate = weights[tensors[3] + d];
    for (var i = 0u; i < IN_WIDTH; i++) {
      let value = input[t * IN_WIDTH + i];
      zGate += weights[gateRow + i] * value;
      zCandidate += weights[candidateRow + i] * value;
    }
    let gate = 1.0 / (1.0 + exp(-clamp(zGate, -30.0, 30.0)));
    let squashed = tanh(clamp(zCandidate, -15.0, 15.0));
    state = gate * state + (1.0 - gate) * squashed;
    output[t * OUT_WIDTH + direction * SIZE + d] = state;
  }
}
`
    const pass: WgslPass = {
      label: `biScan ${op.index}`,
      code,
      dispatch: () => [Math.ceil((2 * size) / WORKGROUP), 1, 1],
    }
    return [pass]
  },
}
