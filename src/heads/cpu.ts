// CPU forward passes and decode for every head, kept separate from the WGSL templates so bundlers drop WebGPU shaders
// from CPU-only initial bundles; what only a retrieve head runs is in `retrieve.cpu.ts`. The head modules (`tag.ts`, `pooled.ts`, `retrieve.ts`) re-export
// these alongside their WGSL templates.

import { denseForward, matmulBias, outputFor } from '../layers/cpu.ts'
import type { HeadForwardOp, OpCache, OpInput } from '../kit/ops.ts'
import type { OpPlan, PooledClassHead, PooledValuesHead, TagHead } from '../types.ts'

export type PooledHead = PooledClassHead | PooledValuesHead

export const tagForward: HeadForwardOp<TagHead>['forward'] = denseForward

export const tagDecode: HeadForwardOp<TagHead>['decode'] = (head, logits, n) => {
  const labels = head.labels
  const width = labels.length
  if (logits.length < n * width) throw new RangeError(`expected ${n * width} logits, got ${logits.length}`)
  const tags: string[] = []
  for (let t = 0; t < n; t++) {
    const base = t * width
    let best = 0
    let bestVal = logits[base]!
    for (let l = 1; l < width; l++) {
      const val = logits[base + l]!
      if (val > bestVal) {
        bestVal = val
        best = l
      }
    }
    tags.push(labels[best]!)
  }
  return tags
}

function fillPool(x: ArrayLike<number>, n: number, inWidth: number, out: Float32Array, argmax?: Int32Array): void {
  const limit = inWidth - 3
  let i = 0
  if (x instanceof Float32Array && x.length >= n * inWidth) {
    for (; i < limit; i += 4) {
      let s0 = 0
      let s1 = 0
      let s2 = 0
      let s3 = 0
      let b0 = 0
      let b1 = 0
      let b2 = 0
      let b3 = 0
      let m0 = Number.NEGATIVE_INFINITY
      let m1 = Number.NEGATIVE_INFINITY
      let m2 = Number.NEGATIVE_INFINITY
      let m3 = Number.NEGATIVE_INFINITY
      for (let t = 0, base = i; t < n; t++, base += inWidth) {
        const v0 = x[base]!
        const v1 = x[base + 1]!
        const v2 = x[base + 2]!
        const v3 = x[base + 3]!
        s0 += v0
        if (v0 > m0) {
          m0 = v0
          b0 = t
        }
        s1 += v1
        if (v1 > m1) {
          m1 = v1
          b1 = t
        }
        s2 += v2
        if (v2 > m2) {
          m2 = v2
          b2 = t
        }
        s3 += v3
        if (v3 > m3) {
          m3 = v3
          b3 = t
        }
      }
      out[i] = s0 / n
      out[i + 1] = s1 / n
      out[i + 2] = s2 / n
      out[i + 3] = s3 / n
      out[inWidth + i] = m0
      out[inWidth + i + 1] = m1
      out[inWidth + i + 2] = m2
      out[inWidth + i + 3] = m3
      if (argmax !== undefined) {
        argmax[i] = b0
        argmax[i + 1] = b1
        argmax[i + 2] = b2
        argmax[i + 3] = b3
      }
    }
  }
  for (; i < inWidth; i++) {
    let sum = 0
    let best = 0
    let max = Number.NEGATIVE_INFINITY
    for (let t = 0, base = i; t < n; t++, base += inWidth) {
      const value = x[base] ?? 0
      sum += value
      if (value > max) {
        max = value
        best = t
      }
    }
    out[i] = sum / n
    out[inWidth + i] = max
    if (argmax !== undefined) argmax[i] = best
  }
}

/**
 * Mean then max over `n` tokens of `x` [n, inWidth]: `2 * inWidth` values, and for each channel the token that holds
 * the max (the first such token on a tie, -1 when `n` is 0). Means accumulate in doubles and are stored as float32.
 */
export function pool(
  x: ArrayLike<number>,
  n: number,
  inWidth: number,
): { readonly pooled: Float32Array; readonly argmax: Int32Array } {
  const pooled = new Float32Array(2 * inWidth)
  const argmax = new Int32Array(inWidth)
  if (n === 0) {
    argmax.fill(-1)
    return { pooled, argmax }
  }
  fillPool(x, n, inWidth, pooled, argmax)
  return { pooled, argmax }
}

// Reusable scratch for uncached poolLinear inference so CPU runs avoid allocating per call.
let poolScratch = new Float32Array(0)

function fillPooledOnly(x: OpInput, n: number, inWidth: number, out: Float32Array): void {
  if (n === 0) {
    out.fill(0, 0, 2 * inWidth)
    return
  }
  fillPool(x, n, inWidth, out)
}

/** Mean and max pool over the tokens, then `logits = W pooled + b`: `op.outWidth` values. */
export function poolLinear(
  op: OpPlan,
  w: Float32Array,
  x: OpInput,
  n: number,
  cache?: OpCache,
  out?: Float32Array,
): Float32Array {
  const { inWidth, outWidth } = op
  const width = 2 * inWidth
  const weightTensor = op.tensors[0]
  const biasTensor = op.tensors[1]
  if (!weightTensor || !biasTensor) {
    throw new Error(`${op.spec.kind} op ${op.index} has ${op.tensors.length} tensors, expected 2`)
  }
  const weight = weightTensor.offset
  const bias = biasTensor.offset
  let vector: Float32Array
  if (cache) {
    const { pooled, argmax } = pool(x, n, inWidth)
    vector = pooled
    cache.set('pooled', pooled)
    cache.set('argmax', argmax)
  } else {
    if (poolScratch.length < width) poolScratch = new Float32Array(width)
    vector = poolScratch
    fillPooledOnly(x, n, inWidth, vector)
  }
  const logits = outputFor(outWidth, cache, out)
  matmulBias(w, weight, bias, vector, logits, 0, 1, width, outWidth, 0)
  return logits
}

export const pooledDecode: HeadForwardOp<PooledHead>['decode'] = (head, logits) => {
  if ('outputs' in head) {
    if (logits.length < head.outputs) throw new RangeError(`expected ${head.outputs} logits, got ${logits.length}`)
    return Array.from(logits.subarray(0, head.outputs))
  }
  const width = head.labels.length
  if (logits.length < width) throw new RangeError(`expected ${width} logits, got ${logits.length}`)
  let best = 0
  for (let l = 1; l < width; l++) if ((logits[l] ?? 0) > (logits[best] ?? 0)) best = l
  return head.labels[best] ?? ''
}
