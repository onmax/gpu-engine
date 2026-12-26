// Op contracts, frozen by K3 with `dense` (src/layers/dense.ts, dense.train.ts) as the reference op.
//
// An op is one layer or one head. It has two halves so the browser runtime never loads training code:
// - `ForwardOp` (src/layers/<kind>.ts, src/heads/<kind>.ts): forward and WGSL. Runtime and trainer share it.
// - `TrainOp` (src/layers/<kind>.train.ts, src/heads/<kind>.train.ts): init and the hand-written backward pass.
// Heads add `decode` (runtime) and `loss` with `encodeGold` (training). Both take the table's ids as an optional last
// argument: a retrieve head needs them to name rows and reads its gold as row ids; other heads ignore them.
//
// Data layout
// - Activations are row-major per token: `x[t * width + i]` for token `t` of `n`. `embed` reads feature rows
//   instead: `rows[t * slots + s]`, an embedding row index or -1 for an empty slot.
// - `w` is the one Float32Array of all parameters. The model plan (src/kit/plan.ts) owns every op's output width,
//   tensor shapes and multiply-adds, in one table (SPEC.md section 5, Tensors), so `defineModel` can check budgets
//   before an op is built. It places an op's tensors contiguously in that table's order and keeps them in
//   `op.tensors`, so an op finds its tensors by position (`const [weight, bias] = op.tensors`) and reads
//   `w[tensor.offset + k]`. Ops never look tensors up by name.
// - A matrix tensor of shape `[rows, cols]` is row-major: element `(r, c)` is at `offset + r * cols + c`.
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
// - With `changed` (the CPU runtime between two similar runs, SPEC.md section 9) `out` already holds the previous run's
//   output for the tokens outside it, each at its place in this run. The op computes the tokens a change in `x` at
//   `changed` reaches, by the same loop, and widens `changed` to them. A pooled or retrieve head ignores it: it
//   returns one row for the whole input.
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
//   offsets and `io.maxTokens` are inlined as `const`; only the token counts arrive, in the uniform.
// - One dispatch covers `count` runs of `length` tokens each, laid out back to back, `n = count * length` tokens in all.
//   A run alone is a count of 1 through the same module, so it gets the values it gets among others. A pass that works
//   per run dispatches `count` workgroups in z: `id.z` is the run, 0 for a run alone. An invocation must not read a
//   token of another run. An op that writes one row per run (a pooled head) writes row `b` for run `b`.
// - Fixed bindings, all in group 0 (src/runtime/program.ts creates the one explicit layout):
//   0 `var<storage, read> weights: array<f32>`, the same dequantized array the CPU uses;
//   1 `var<uniform> params: Params` with `struct Params { n: u32, length: u32 }`, or its first fields;
//   2 `var<storage, read> input: array<i32>` (embed rows) or `array<f32>` (activations);
//   3 `var<storage, read_write> output: array<f32>`;
//   4 `var<storage, read_write> temp: array<f32>`, for an op with more than one pass: a pass may write it and a later
//     pass of the same op read it. It holds at least `max(n, min(65, io.maxTokens)) * io.maxWidth` floats for one run
//     of `n` tokens and `2 * io.maxWidth` per token for more. Its contents do not survive the op.
//   A module declares only the bindings it uses. It may declare 0, 2, 3 and 4 as `array<vec4<f32>>` when the widths and
//   offsets it uses are multiples of 4, so that no value lies in a last vector that the buffer cuts short.
// - `dispatch(n, count)` returns workgroup counts; invocations past the end return early. A dimension takes 65535
//   workgroups at most, so a pass numbers its invocations with `INVOCATION` over x and y and counts them with
//   `workgroups` (src/kit/dispatch.ts). Softmax, argmax and decode stay on the CPU.

import type { Gold, Head, HeadOutput, Layer, OpPlan, OpSpec, Random } from '../types.ts'

/** Values an op's forward pass keeps for its backward pass, by name. */
export type OpCache = Map<string, Float32Array | Int32Array>

/** `Int32Array` feature rows for `embed`, `Float32Array` activations for every other op. */
export type OpInput = Float32Array | Int32Array

/** The tokens from `from` up to `to`. Empty at the place where tokens were only removed. */
export interface TokenSpan {
  from: number
  to: number
}

/** Shapes the WGSL template inlines as `const`. Only the token count arrives at run time. */
export interface WgslIo {
  readonly maxTokens: number
  /** The widest activation in the model: scratch and `temp` buffers hold this many floats per token. */
  readonly maxWidth: number
}

/** One compute pass: a complete WGSL module with entry `main` and the fixed bindings above. */
export interface WgslPass {
  readonly label: string
  readonly code: string
  /** Workgroup counts for `n` tokens in all, of `count` runs. */
  dispatch(n: number, count: number): readonly [x: number, y: number, z: number]
}

export interface ForwardOp<S extends OpSpec = OpSpec> {
  /** Runs `n` tokens. Fills `cache` for the backward pass when given, or writes into `out` when no cache is needed. */
  forward(
    op: OpPlan<S>,
    w: Float32Array,
    x: OpInput,
    n: number,
    cache?: OpCache,
    out?: Float32Array,
    changed?: TokenSpan,
  ): Float32Array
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
  /** Turns logits for `n` tokens into the raw head output. A retrieve head's logits are one score per id in `ids`. */
  decode(head: H, logits: Float32Array, n: number, ids?: readonly string[]): HeadOutput<H>
}

/**
 * Gold in the numeric form `loss` takes: label indices, values or row indices. Values stay doubles, as given, so the
 * loss compares the gold the data holds rather than its float32 rounding.
 */
export type EncodedGold = Int32Array | Float64Array

/** The tokens of one input: `count` the featurized ones (at most `input.max`), `tokens` all of them before the cut. */
export interface TokenCount {
  readonly count: number
  readonly tokens: number
}

export interface HeadTrainOp<H extends Head = Head> extends TrainOp<H> {
  /** A retrieve head encodes gold ids as row indices into `ids`. */
  encodeGold(head: H, gold: Gold, tokens: TokenCount, ids?: readonly string[]): EncodedGold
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
