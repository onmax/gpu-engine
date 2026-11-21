// Checks an op's hand-written backward pass against central differences of its forward pass, for every weight and
// every input value, and checks the rest of the backward contract in src/kit/ops.ts on the way.

import type { ForwardOp, OpCache, OpInput, PlanContext, TrainOp } from '../../src/kit/ops.ts'
import type { OpPlan, OpSpec, Random, TensorSpec } from '../../src/types.ts'

/** A seeded generator for tests (mulberry32), independent of src/kit/rng.ts. */
export function testRandom(seed: number): Random {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let x = state
    x = Math.imul(x ^ (x >>> 15), x | 1)
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61)
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}

/** A planning context for ops that ignore it. Ops that read the input or row layout (embed) pass their own. */
export function emptyContext(max = 8): PlanContext {
  return { input: { kind: 'tokens', max, rows: [] }, layout: { slots: 0, rows: 0, blocks: [] }, index: 0 }
}

/**
 * Plans one op the way the model plan does: its tensors placed contiguously in the order `plan` returns them,
 * starting at `offset`, so tests catch an op that ignores its offsets.
 */
export function planOp<S extends OpSpec>(
  op: ForwardOp<S>,
  spec: S,
  inWidth: number,
  options: { readonly ctx?: PlanContext; readonly offset?: number } = {},
): { readonly op: OpPlan<S>; readonly size: number } {
  const ctx = options.ctx ?? emptyContext()
  const shape = op.plan(spec, inWidth, ctx)
  let offset = options.offset ?? 0
  const tensors: TensorSpec[] = shape.tensors.map((tensor) => {
    const length = tensor.shape.reduce((product, dim) => product * dim, 1)
    const placed = { ...tensor, offset, length }
    offset += length
    return placed
  })
  return {
    op: { index: ctx.index, spec, inWidth, outWidth: shape.outWidth, tensors, macs: shape.macs },
    size: offset,
  }
}

export interface GradcheckShapes {
  readonly inWidth: number
  readonly n: number
  readonly ctx?: PlanContext
  /** Default: uniform floats in [-1, 1). Pass `Int32Array` feature rows for `embed`. */
  readonly input?: OpInput
  /** Draws every weight uniformly from [-scale, scale). Default 0.8. */
  readonly weightScale?: number
  readonly seed?: number
  /** Finite-difference step. Default 1e-3. */
  readonly epsilon?: number
  /** A gradient passes when |analytic - numeric| <= absolute + relative * |numeric|. Default 1e-3 and 1e-2. */
  readonly absolute?: number
  readonly relative?: number
}

export interface GradcheckResult {
  /** Weights checked: every parameter of the op. */
  readonly weights: number
  /** Input values checked: `n * inWidth`, or 0 for integer rows. */
  readonly inputs: number
}

/** Parameters before and after the op's tensors, to catch reads and writes outside them. */
const PAD = 3

function same(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false
  for (let k = 0; k < a.length; k++) if (!Object.is(a[k], b[k])) return false
  return true
}

/**
 * The loss is `sum of y[k] * r[k]` over the forward output for a fixed random `r`, so `dy = r`. Throws with every
 * failing weight or input; returns how many values it checked.
 */
export function gradcheck<S extends OpSpec>(
  ops: { readonly forward: ForwardOp<S>; readonly train: TrainOp<S> },
  spec: S,
  shapes: GradcheckShapes,
): GradcheckResult {
  const { forward, train } = ops
  const { inWidth, n } = shapes
  const epsilon = shapes.epsilon ?? 1e-3
  const absolute = shapes.absolute ?? 1e-3
  const relative = shapes.relative ?? 1e-2
  const scale = shapes.weightScale ?? 0.8
  const random = testRandom(shapes.seed ?? 42)
  const failures: string[] = []
  const fail = (message: string) => failures.push(message)

  const { op, size } = planOp(forward, spec, inWidth, { ctx: shapes.ctx, offset: PAD })
  const total = size + PAD
  const first = PAD
  const end = size

  // init writes the op's tensors only.
  const initial = new Float32Array(total).fill(Number.NaN)
  train.init(op, initial, testRandom(7))
  for (let k = 0; k < total; k++) {
    const inside = k >= first && k < end
    const value = initial[k] ?? Number.NaN
    if (inside && !Number.isFinite(value)) fail(`init left weight ${k - first} unset`)
    if (!inside && !Number.isNaN(value)) fail(`init wrote parameter ${k} outside the op's tensors`)
  }

  const w = new Float32Array(total)
  for (let k = first; k < end; k++) w[k] = (random() * 2 - 1) * scale
  const x = shapes.input ?? Float32Array.from({ length: n * inWidth }, () => random() * 2 - 1)

  const plain = forward.forward(op, w, x, n)
  if (plain.length !== n * op.outWidth) fail(`forward returned ${plain.length} values, expected ${n * op.outWidth}`)
  const r = Float32Array.from({ length: plain.length }, () => random() * 2 - 1)
  const loss = (output: Float32Array) => {
    let sum = 0
    for (let k = 0; k < output.length; k++) sum += (output[k] ?? 0) * (r[k] ?? 0)
    return sum
  }

  const cache: OpCache = new Map()
  const wBefore = w.slice()
  const xBefore = x.slice()
  const y = forward.forward(op, w, x, n, cache)
  if (!same(y, plain)) fail('forward with a cache differs from forward without one')

  const cacheBefore = new Map([...cache].map(([name, value]) => [name, value.slice()]))
  const dy = r.slice()
  const grads = Float32Array.from({ length: total }, () => random() * 2 - 1)
  const gradsBefore = grads.slice()
  const dx = train.backward(op, w, grads, cache, dy, n)

  if (!same(w, wBefore)) fail('forward or backward wrote the weights')
  if (!same(x, xBefore)) fail('forward or backward wrote the input')
  if (!same(dy, r)) fail('backward wrote dy')
  for (const [name, value] of cacheBefore)
    if (!same(cache.get(name) ?? [], value)) fail(`backward wrote cache '${name}'`)
  for (let k = 0; k < total; k++) {
    if ((k < first || k >= end) && grads[k] !== gradsBefore[k]) fail(`backward wrote gradient ${k} outside the op`)
  }

  const check = (what: string, analytic: number, numeric: number) => {
    if (!(Math.abs(analytic - numeric) <= absolute + relative * Math.abs(numeric))) {
      fail(`${what}: analytic ${analytic}, numeric ${numeric}`)
    }
  }

  // Weights: backward adds into grads, so the gradient is the difference from the prefilled values.
  let weights = 0
  for (let k = first; k < end; k++) {
    const original = w[k] ?? 0
    w[k] = original + epsilon
    const up = w[k] ?? 0
    const lossUp = loss(forward.forward(op, w, x, n))
    w[k] = original - epsilon
    const down = w[k] ?? 0
    const lossDown = loss(forward.forward(op, w, x, n))
    w[k] = original
    check(`weight ${k - first}`, (grads[k] ?? 0) - (gradsBefore[k] ?? 0), (lossUp - lossDown) / (up - down))
    weights++
  }

  let inputs = 0
  if (x instanceof Float32Array) {
    if (!dx || dx.length !== n * inWidth) {
      fail(`backward returned ${dx?.length ?? 'no'} input gradients, expected ${n * inWidth}`)
    } else {
      const xs = x.slice()
      for (let k = 0; k < xs.length; k++) {
        const original = xs[k] ?? 0
        xs[k] = original + epsilon
        const up = xs[k] ?? 0
        const lossUp = loss(forward.forward(op, w, xs, n))
        xs[k] = original - epsilon
        const down = xs[k] ?? 0
        const lossDown = loss(forward.forward(op, w, xs, n))
        xs[k] = original
        check(`input ${k}`, dx[k] ?? 0, (lossUp - lossDown) / (up - down))
        inputs++
      }
    }
  } else if (dx !== undefined) {
    fail('backward returned an input gradient for integer rows')
  }

  if (failures.length > 0) {
    const shown = failures.slice(0, 20).join('\n  ')
    throw new Error(`gradcheck ${spec.kind}: ${failures.length} failures\n  ${shown}`)
  }
  return { weights, inputs }
}
