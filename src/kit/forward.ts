// The only forward pass. The trainer and the CPU runtime both import it. Owner: K2.

import { headForwardOps } from '../heads/index.ts'
import { forwardOps } from '../layers/index.ts'
import { kindOf } from './plan.ts'
import type { ForwardOp, ForwardRegistry, HeadForwardRegistry, OpCache, OpInput } from './ops.ts'
import type { ModelPlan, OpSpec } from '../types.ts'

/** The ops a forward pass runs. Tests pass fake ops; everything else uses `defaultOps`. */
export interface OpRegistry {
  readonly layers: ForwardRegistry
  readonly heads: HeadForwardRegistry
}

export const defaultOps: OpRegistry = { layers: forwardOps, heads: headForwardOps }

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

/**
 * Walks the plan over `n` tokens of feature rows (`rows[t * plan.slots + s]`) and returns the logits: `n * outWidth`
 * values for a tag head, `outWidth` for a pooled or retrieve head. Fills `caches[i]` for op `i` when given.
 */
export function forward(
  modelPlan: ModelPlan,
  weights: Float32Array,
  rows: Int32Array,
  n: number,
  caches?: OpCache[],
  ops: OpRegistry = defaultOps,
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
  let x: OpInput = rows
  let out: Float32Array = new Float32Array(0)
  for (const op of modelPlan.ops) {
    const cache = caches === undefined ? undefined : (caches[op.index] = new Map())
    out = opFor(ops, op.spec).forward(op, weights, x, n, cache)
    const perInput = op.spec.kind === 'pooled' || op.spec.kind === 'retrieve'
    const expected = perInput ? op.outWidth : n * op.outWidth
    if (out.length !== expected) {
      throw new RangeError(`op ${op.index} (${op.spec.kind}) returned ${out.length} values, expected ${expected}`)
    }
    x = out
  }
  return out
}
