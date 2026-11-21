// Op contracts, frozen by K3 with `dense` (src/layers/dense.ts, dense.train.ts) as the reference op.
//
// An op is one layer or one head. It has two halves so the browser runtime never loads training code:
// - `ForwardOp` (src/layers/<kind>.ts, src/heads/<kind>.ts): plan, forward, WGSL. Runtime and trainer share it.
// - `TrainOp` (src/layers/<kind>.train.ts, src/heads/<kind>.train.ts): init and the hand-written backward pass.
// Heads add `decode` (runtime) and `loss` with `encodeGold` (training).
//
// Data layout
// - Activations are row-major per token: `x[t * width + i]` for token `t` of `n`. `embed` reads feature rows
//   instead: `rows[t * slots + s]`, an embedding row index or -1 for an empty slot.
// - `w` is the one Float32Array of all parameters. `plan` returns the op's tensors in a fixed order; the model
//   plan places them contiguously in that order and keeps it in `op.tensors`, so an op finds its tensors by
//   position (`const [weight, bias] = op.tensors`) and reads `w[tensor.offset + k]`. Tensor names may gain a
//   prefix in the model plan; ops never look tensors up by name.
// - A matrix tensor of shape `[rows, cols]` is row-major: element `(r, c)` is at `offset + r * cols + c`.
//
// plan(spec, inWidth, ctx)
// - Pure. Returns the output width, the tensor shapes and the multiply-adds per token. Throws nothing: the
//   definition was validated before planning.
//
// forward(op, w, x, n, cache?)
// - Reads `n * op.inWidth` input values (or `n * slots` rows) and returns a new Float32Array of
//   `n * op.outWidth`. It never writes `w` or `x`, and its result does not depend on whether `cache` is given.
// - Arithmetic: sums accumulate in JavaScript numbers (doubles) and each stored value is rounded to float32
//   once, so the trainer and the CPU runtime agree bitwise and the WGSL template (float32 throughout) stays
//   within 1e-5 of it for the widths in the catalog.
// - With `cache` it stores what its backward pass needs under op-local names (dense: `x`, the input, and `y`,
//   the output after the activation). It may store references to `x` and to its result, so nobody writes an
//   activation after passing it on. The forward walk gives each op its own cache.
//
// init(op, w, random)
// - Writes initial values into this op's tensors only, drawing from the seeded `random` in a fixed order, so
//   one seed gives the same weights everywhere.
//
// backward(op, w, grads, cache, dy, n)
// - `dy` is the gradient of the loss with respect to the forward output, `n * op.outWidth` values.
// - Adds (never assigns) the gradient of every one of its tensors into `grads` at the same offsets as `w`,
//   touches no other entry of `grads`, and returns a new Float32Array with the gradient of the input
//   (`n * op.inWidth`), or `undefined` when the input is integer rows (`embed`). It never writes `w`, the cache
//   or `dy`. test/helpers/gradcheck.ts checks all of this against central differences.
//
// wgsl(op, io) -> WgslPass[]
// - One or more passes run in order, each a complete WGSL module with entry `main`. Widths, taps, tensor
//   offsets and `io.maxTokens` are inlined as `const`; only the token count arrives, in the uniform.
// - Fixed bindings, all in group 0 (src/runtime/program.ts creates the one explicit layout):
//   0 `var<storage, read> weights: array<f32>`, the same dequantized array the CPU uses;
//   1 `var<uniform> params: Params` with `struct Params { n: u32 }`;
//   2 `var<storage, read> input: array<i32>` (embed rows) or `array<f32>` (activations);
//   3 `var<storage, read_write> output: array<f32>`;
//   4 `var<storage, read_write> temp: array<f32>`, `io.maxTokens * io.maxWidth` floats, for an op with more
//     than one pass: a pass may write it and a later pass of the same op read it. Its contents do not survive
//     the op.
//   A module declares only the bindings it uses.
// - `dispatch(n)` returns workgroup counts; invocations past the end return early. Softmax, argmax and decode
//   stay on the CPU.

import type {
  Gold,
  Head,
  HeadOutput,
  Layer,
  OpPlan,
  OpSpec,
  Random,
  RowLayout,
  TensorShape,
  TokensInput,
} from '../types.ts'

/** What `plan` knows besides the spec and the input width. */
export interface PlanContext {
  readonly input: TokensInput
  readonly layout: RowLayout
  /** Position of this op in the plan. */
  readonly index: number
}

/** What an op asks the plan for. The plan places the tensors and sums the multiply-adds. */
export interface OpShape {
  readonly outWidth: number
  readonly tensors: readonly TensorShape[]
  /** Multiply-adds per token. */
  readonly macs: number
}

/** Values an op's forward pass keeps for its backward pass, by name. */
export type OpCache = Map<string, Float32Array | Int32Array>

/** `Int32Array` feature rows for `embed`, `Float32Array` activations for every other op. */
export type OpInput = Float32Array | Int32Array

/** Shapes the WGSL template inlines as `const`. Only the token count arrives at run time. */
export interface WgslIo {
  readonly maxTokens: number
  /** The widest activation in the model: scratch and `temp` buffers hold `maxTokens * maxWidth` floats. */
  readonly maxWidth: number
}

/** One compute pass: a complete WGSL module with entry `main` and the fixed bindings above. */
export interface WgslPass {
  readonly label: string
  readonly code: string
  /** Workgroup counts for `n` tokens. */
  dispatch(n: number): readonly [x: number, y: number, z: number]
}

export interface ForwardOp<S extends OpSpec = OpSpec> {
  plan(spec: S, inWidth: number, ctx: PlanContext): OpShape
  /** Runs `n` tokens. Fills `cache` for the backward pass when given. */
  forward(op: OpPlan<S>, w: Float32Array, x: OpInput, n: number, cache?: OpCache): Float32Array
  wgsl(op: OpPlan<S>, io: WgslIo): readonly WgslPass[]
}

export interface TrainOp<S extends OpSpec = OpSpec> {
  /** Writes initial values for this op's tensors into `w`. */
  init(op: OpPlan<S>, w: Float32Array, random: Random): void
  /** Adds this op's weight gradients into `grads` and returns the input gradient (`undefined` for `embed`). */
  backward(
    op: OpPlan<S>,
    w: Float32Array,
    grads: Float32Array,
    cache: OpCache,
    dy: Float32Array,
    n: number,
  ): Float32Array | undefined
}

export interface HeadForwardOp<H extends Head = Head> extends ForwardOp<H> {
  /** Turns logits for `n` tokens into the raw head output. */
  decode(head: H, logits: Float32Array, n: number): HeadOutput<H>
}

/** Gold in the numeric form `loss` takes: label indices, values or row indices. */
export type EncodedGold = Int32Array | Float32Array

export interface HeadTrainOp<H extends Head = Head> extends TrainOp<H> {
  encodeGold(head: H, gold: Gold, n: number): EncodedGold
  /** Mean loss over the tokens (or the input) and the gradient of the logits. */
  loss(
    head: H,
    logits: Float32Array,
    gold: EncodedGold,
    n: number,
  ): { readonly loss: number; readonly dLogits: Float32Array }
}

type LayerOf<K extends Layer['kind']> = Extract<Layer, { kind: K }>

export type ForwardRegistry = { readonly [K in Layer['kind']]: ForwardOp<LayerOf<K>> }
export type TrainRegistry = { readonly [K in Layer['kind']]: TrainOp<LayerOf<K>> }

type HeadOf<K extends Head['kind']> = Extract<Head, { kind: K }>

export type HeadForwardRegistry = { readonly [K in Head['kind']]: HeadForwardOp<HeadOf<K>> }
export type HeadTrainRegistry = { readonly [K in Head['kind']]: HeadTrainOp<HeadOf<K>> }
