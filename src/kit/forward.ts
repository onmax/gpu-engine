// The only forward pass. The trainer and the CPU runtime both import it. Owner: K2.
// Imports only the CPU forward functions (not the WGSL templates), so bundlers drop WebGPU shaders from CPU builds.

import { poolLinear, tagForward } from '../heads/cpu.ts'
import { biScanForward, convForward, denseForward, embedForward } from '../layers/cpu.ts'
import { isPerInput, kindOf } from './plan.ts'
import type { ForwardOp, ForwardRegistry, HeadForwardRegistry, OpCache, OpInput, TokenSpan } from './ops.ts'
import type { BiScanLayer, ConvLayer, DenseLayer, EmbedLayer, ModelPlan, OpPlan, OpSpec, TagHead } from '../types.ts'

/** The ops a forward pass runs. Tests pass fake ops; default CPU runs dispatch directly without pulling WGSL. */
export interface OpRegistry {
  readonly layers: ForwardRegistry
  readonly heads: HeadForwardRegistry
}

/** Method-typed forward runner so per-op functions assign to `CpuOp` without casts or WGSL imports. */
interface CpuOp<S extends OpSpec = OpSpec> {
  forward(
    op: OpPlan<S>,
    w: Float32Array,
    x: OpInput,
    n: number,
    cache?: OpCache,
    out?: Float32Array,
    changed?: TokenSpan,
  ): Float32Array
}

const embedCpu: CpuOp<EmbedLayer> = { forward: embedForward }
const convCpu: CpuOp<ConvLayer> = { forward: convForward }
const biScanCpu: CpuOp<BiScanLayer> = { forward: biScanForward }
const denseCpu: CpuOp<DenseLayer> = { forward: denseForward }
const tagCpu: CpuOp<TagHead> = { forward: tagForward }
const pooledCpu: CpuOp = { forward: poolLinear }

function builtinOpFor(spec: OpSpec): CpuOp {
  switch (spec.kind) {
    case 'embed':
      return embedCpu
    case 'conv':
      return convCpu
    case 'biScan':
      return biScanCpu
    case 'dense':
      return denseCpu
    case 'tag':
      return tagCpu
    case 'pooled':
    case 'retrieve':
      return pooledCpu
    default:
      throw new Error(`no forward op for kind '${kindOf(spec)}'`)
  }
}

function opFor(ops: OpRegistry, spec: OpSpec): ForwardOp {
  switch (spec.kind) {
    case 'embed':
      return ops.layers.embed
    case 'conv':
      return ops.layers.conv
    case 'biScan':
      return ops.layers.biScan
    case 'dense':
      return ops.layers.dense
    case 'tag':
      return ops.heads.tag
    case 'pooled':
      return ops.heads.pooled
    case 'retrieve':
      return ops.heads.retrieve
    default:
      throw new Error(`no forward op for kind '${kindOf(spec)}'`)
  }
}

/** Reusable ping-pong activation buffers for uncached CPU inference. */
export interface ForwardScratch {
  readonly a: Float32Array
  readonly b: Float32Array
}

/** The output of every op of one run, which the next run updates in place. */
export interface KeptOutputs {
  /** Per op, at least the values it returns for `n` tokens. Outside `changed` they are already this run's. */
  readonly outputs: readonly Float32Array[]
  /** The tokens whose feature rows changed. The walk widens it to the tokens whose last output changed. */
  readonly changed: TokenSpan
}

/** Allocates two activation buffers large enough for every op in `modelPlan` on inputs of at most `maxTokens` tokens. */
export function createForwardScratch(modelPlan: ModelPlan, maxTokens = modelPlan.maxTokens): ForwardScratch {
  let size = 0
  for (const op of modelPlan.ops) {
    size = Math.max(size, isPerInput(op) ? op.outWidth : maxTokens * op.outWidth)
  }
  return { a: new Float32Array(size), b: new Float32Array(size) }
}

/**
 * Walks the plan over `n` tokens of feature rows (`rows[t * plan.slots + s]`) and returns the logits: `n * outWidth`
 * values for a tag head, `outWidth` for a pooled or retrieve head. Fills `caches[i]` for op `i` when given.
 * When `scratch` is passed without `caches`, ops write into its ping-pong buffers and the caller reads the first
 * `expected` floats of the returned array. When `kept` is passed, without `caches` or `ops`, op `i` updates
 * `kept.outputs[i]` and the walk returns the last of them.
 */
export function forward(
  modelPlan: ModelPlan,
  weights: Float32Array,
  rows: Int32Array,
  n: number,
  caches?: OpCache[],
  ops?: OpRegistry,
  scratch?: ForwardScratch,
  kept?: KeptOutputs,
): Float32Array {
  if (weights.length !== modelPlan.size) {
    throw new RangeError(`expected ${modelPlan.size} weights, got ${weights.length}`)
  }
  if (!Number.isInteger(n) || n < 0 || n > modelPlan.maxTokens) {
    throw new RangeError(`n is ${n}, expected an integer from 0 to ${modelPlan.maxTokens}`)
  }
  if (rows.length < n * modelPlan.slots) {
    throw new RangeError(`expected ${n * modelPlan.slots} feature rows for ${n} tokens, got ${rows.length}`)
  }
  const useScratch = scratch !== undefined && caches === undefined
  const reuse = caches === undefined ? kept : undefined
  let x: OpInput = rows
  let out: Float32Array | undefined
  const { ops: planOps } = modelPlan
  for (let i = 0; i < planOps.length; i++) {
    const op = planOps[i]!
    const cache = caches === undefined ? undefined : (caches[op.index] = new Map())
    const target =
      reuse === undefined ? (useScratch ? ((i & 1) === 0 ? scratch.a : scratch.b) : undefined) : reuse.outputs[i]
    const run = ops === undefined ? builtinOpFor(op.spec) : opFor(ops, op.spec)
    out = run.forward(op, weights, x, n, cache, target, reuse?.changed)
    const expected = isPerInput(op) ? op.outWidth : n * op.outWidth
    if (target !== undefined ? out.length < expected : out.length !== expected) {
      throw new RangeError(`op ${op.index} (${op.spec.kind}) returned ${out.length} values, expected ${expected}`)
    }
    x = out
  }
  return out ?? new Float32Array(0)
}
