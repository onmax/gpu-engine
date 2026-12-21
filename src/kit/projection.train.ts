import type { DenseLayer, TagHead } from '../types.ts'
import type { OpCache, TrainOp } from './ops.ts'
import { projectionTensors } from './projection.ts'

function cached(cache: OpCache, kind: string, name: string) {
  const value = cache.get(name)
  if (!value) throw new Error(`${kind} backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

// Shared scratch buffer for pre-activation gradients so the accumulation loops stay monomorphic on Float64Array.
let dzScratch = new Float64Array(0)

export const projectionTrain: TrainOp<DenseLayer | TagHead> = {
  // He uniform for relu, Glorot for the other activations and tag logits. Biases start at zero.
  init(op, w, random) {
    const { inWidth, outWidth, spec } = op
    const { weight, bias } = projectionTensors(op)
    const relu = spec.kind === 'dense' && spec.activation === 'relu'
    const limit = Math.sqrt(6 / (relu ? inWidth : inWidth + outWidth))
    for (let k = 0; k < outWidth * inWidth; k++) w[weight + k] = (random() * 2 - 1) * limit
    w.fill(0, bias, bias + outWidth)
  },

  backward(op, w, grads, cache, dy, n) {
    const { inWidth, outWidth, spec } = op
    const { weight, bias } = projectionTensors(op)
    const x = cached(cache, spec.kind, 'x')
    const total = n * outWidth

    // Tag logits already have the gradient before activation. Dense recovers it from the stored output.
    if (dzScratch.length < total) dzScratch = new Float64Array(total)
    const dz = dzScratch
    if (spec.kind === 'dense') {
      const { activation } = spec
      const y = cached(cache, spec.kind, 'y')
      if (activation === 'relu') {
        for (let k = 0; k < total; k++) dz[k] = y[k]! > 0 ? dy[k]! : 0
      } else if (activation === 'tanh') {
        for (let k = 0; k < total; k++) {
          const out = y[k]!
          dz[k] = dy[k]! * (1 - out * out)
        }
      } else {
        for (let k = 0; k < total; k++) dz[k] = dy[k]!
      }
    } else {
      for (let k = 0; k < total; k++) dz[k] = dy[k]!
    }

    // Keep 4 double-precision accumulators in registers across t (for dW) and o (for dx), rounding only on store.
    const inLimit = inWidth - 3
    for (let o = 0; o < outWidth; o++) {
      let biasSum = 0
      for (let t = 0; t < n; t++) biasSum += dz[t * outWidth + o]!
      grads[bias + o] = grads[bias + o]! + biasSum
      const wRow = weight + o * inWidth
      let i = 0
      for (; i < inLimit; i += 4) {
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let t = 0; t < n; t++) {
          const d = dz[t * outWidth + o]!
          if (d === 0) continue
          const xAt = t * inWidth + i
          s0 += d * x[xAt]!
          s1 += d * x[xAt + 1]!
          s2 += d * x[xAt + 2]!
          s3 += d * x[xAt + 3]!
        }
        grads[wRow + i] = grads[wRow + i]! + s0
        grads[wRow + i + 1] = grads[wRow + i + 1]! + s1
        grads[wRow + i + 2] = grads[wRow + i + 2]! + s2
        grads[wRow + i + 3] = grads[wRow + i + 3]! + s3
      }
      for (; i < inWidth; i++) {
        let s = 0
        for (let t = 0; t < n; t++) {
          const d = dz[t * outWidth + o]!
          if (d !== 0) s += d * x[t * inWidth + i]!
        }
        grads[wRow + i] = grads[wRow + i]! + s
      }
    }

    const dx = new Float32Array(n * inWidth)
    for (let t = 0; t < n; t++) {
      const dzRow = t * outWidth
      const xRow = t * inWidth
      let i = 0
      for (; i < inLimit; i += 4) {
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let o = 0; o < outWidth; o++) {
          const d = dz[dzRow + o]!
          if (d === 0) continue
          const wAt = weight + o * inWidth + i
          s0 += w[wAt]! * d
          s1 += w[wAt + 1]! * d
          s2 += w[wAt + 2]! * d
          s3 += w[wAt + 3]! * d
        }
        dx[xRow + i] = s0
        dx[xRow + i + 1] = s1
        dx[xRow + i + 2] = s2
        dx[xRow + i + 3] = s3
      }
      for (; i < inWidth; i++) {
        let s = 0
        for (let o = 0; o < outWidth; o++) {
          const d = dz[dzRow + o]!
          if (d !== 0) s += w[weight + o * inWidth + i]! * d
        }
        dx[xRow + i] = s
      }
    }
    return dx
  },
}
