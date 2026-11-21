// Op contracts. Draft by F0; K3 freezes it by building `dense` against it.
//
// An op is one layer or one head. It has two halves so the browser runtime never loads training code:
// - `ForwardOp` (src/layers/<kind>.ts, src/heads/<kind>.ts): plan, forward, WGSL. Runtime and trainer share it.
// - `TrainOp` (src/layers/<kind>.train.ts, src/heads/<kind>.train.ts): init and the hand-written backward pass.
// Heads add `decode` (runtime) and `loss` with `encodeGold` (training).
//
// Activations are row-major per token: `x[t * width + i]`. Accumulate in doubles, store float32.
// `w` is the one Float32Array of all parameters; an op reads its tensors at `op.tensors[i].offset`.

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
  readonly maxWidth: number
}

/**
 * One compute pass: a complete WGSL module with entry `main`.
 * Fixed bindings: 0 = all weights `array<f32>`, 1 = uniform `{ n: u32 }`,
 * 2 = input (`array<i32>` rows for embed, `array<f32>` otherwise), 3 = output `array<f32>`.
 */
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
