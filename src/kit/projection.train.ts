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
    const { inWidth, outWidth, spec, tensors } = op
    const weightTensor = tensors[0]
    const biasTensor = tensors[1]
    if (!weightTensor || !biasTensor) {
      throw new Error(`${spec.kind} op ${op.index} has ${tensors.length} tensors, expected 2`)
    }
    const weight = weightTensor.offset
    const bias = biasTensor.offset
    const x = cached(cache, spec.kind, 'x')
    const total = n * outWidth

    // Tag logits already have the gradient before activation. Dense recovers it from the stored output.
    // Keep dz strictly monomorphic Float64Array so inner loops avoid V8 TurboFan deopt.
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

    // Tile dW 2 outputs x 4 inputs in double-precision registers across t, rounding only on store.
    const inLimit = inWidth - 3
    const outPairLimit = outWidth - 1
    let o = 0
    for (; o < outPairLimit; o += 2) {
      let biasSum0 = 0
      let biasSum1 = 0
      for (let t = 0; t < n; t++) {
        const dzAt = t * outWidth + o
        biasSum0 += dz[dzAt]!
        biasSum1 += dz[dzAt + 1]!
      }
      grads[bias + o] = grads[bias + o]! + biasSum0
      grads[bias + o + 1] = grads[bias + o + 1]! + biasSum1
      const wRow0 = weight + o * inWidth
      const wRow1 = wRow0 + inWidth
      let i = 0
      for (; i < inLimit; i += 4) {
        let a0 = 0
        let a1 = 0
        let a2 = 0
        let a3 = 0
        let b0 = 0
        let b1 = 0
        let b2 = 0
        let b3 = 0
        for (let t = 0; t < n; t++) {
          const dzAt = t * outWidth + o
          const d0 = dz[dzAt]!
          const d1 = dz[dzAt + 1]!
          if (d0 === 0 && d1 === 0) continue
          const xAt = t * inWidth + i
          const x0 = x[xAt]!
          const x1 = x[xAt + 1]!
          const x2 = x[xAt + 2]!
          const x3 = x[xAt + 3]!
          if (d0 !== 0) {
            a0 += d0 * x0
            a1 += d0 * x1
            a2 += d0 * x2
            a3 += d0 * x3
          }
          if (d1 !== 0) {
            b0 += d1 * x0
            b1 += d1 * x1
            b2 += d1 * x2
            b3 += d1 * x3
          }
        }
        grads[wRow0 + i] = grads[wRow0 + i]! + a0
        grads[wRow0 + i + 1] = grads[wRow0 + i + 1]! + a1
        grads[wRow0 + i + 2] = grads[wRow0 + i + 2]! + a2
        grads[wRow0 + i + 3] = grads[wRow0 + i + 3]! + a3
        grads[wRow1 + i] = grads[wRow1 + i]! + b0
        grads[wRow1 + i + 1] = grads[wRow1 + i + 1]! + b1
        grads[wRow1 + i + 2] = grads[wRow1 + i + 2]! + b2
        grads[wRow1 + i + 3] = grads[wRow1 + i + 3]! + b3
      }
      for (; i < inWidth; i++) {
        let s0 = 0
        let s1 = 0
        for (let t = 0; t < n; t++) {
          const dzAt = t * outWidth + o
          const d0 = dz[dzAt]!
          const d1 = dz[dzAt + 1]!
          if (d0 === 0 && d1 === 0) continue
          const xv = x[t * inWidth + i]!
          if (d0 !== 0) s0 += d0 * xv
          if (d1 !== 0) s1 += d1 * xv
        }
        grads[wRow0 + i] = grads[wRow0 + i]! + s0
        grads[wRow1 + i] = grads[wRow1 + i]! + s1
      }
    }
    for (; o < outWidth; o++) {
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

    // Tile dx 2 tokens x 4 inputs in double-precision registers across o.
    const dx = new Float32Array(n * inWidth)
    const tokenPairLimit = n - 1
    let t = 0
    for (; t < tokenPairLimit; t += 2) {
      const dzRow0 = t * outWidth
      const dzRow1 = dzRow0 + outWidth
      const xRow0 = t * inWidth
      const xRow1 = xRow0 + inWidth
      let i = 0
      for (; i < inLimit; i += 4) {
        let a0 = 0
        let a1 = 0
        let a2 = 0
        let a3 = 0
        let b0 = 0
        let b1 = 0
        let b2 = 0
        let b3 = 0
        for (let out = 0; out < outWidth; out++) {
          const d0 = dz[dzRow0 + out]!
          const d1 = dz[dzRow1 + out]!
          if (d0 === 0 && d1 === 0) continue
          const wAt = weight + out * inWidth + i
          const w0 = w[wAt]!
          const w1 = w[wAt + 1]!
          const w2 = w[wAt + 2]!
          const w3 = w[wAt + 3]!
          if (d0 !== 0) {
            a0 += w0 * d0
            a1 += w1 * d0
            a2 += w2 * d0
            a3 += w3 * d0
          }
          if (d1 !== 0) {
            b0 += w0 * d1
            b1 += w1 * d1
            b2 += w2 * d1
            b3 += w3 * d1
          }
        }
        dx[xRow0 + i] = a0
        dx[xRow0 + i + 1] = a1
        dx[xRow0 + i + 2] = a2
        dx[xRow0 + i + 3] = a3
        dx[xRow1 + i] = b0
        dx[xRow1 + i + 1] = b1
        dx[xRow1 + i + 2] = b2
        dx[xRow1 + i + 3] = b3
      }
      for (; i < inWidth; i++) {
        let s0 = 0
        let s1 = 0
        for (let out = 0; out < outWidth; out++) {
          const d0 = dz[dzRow0 + out]!
          const d1 = dz[dzRow1 + out]!
          if (d0 === 0 && d1 === 0) continue
          const wv = w[weight + out * inWidth + i]!
          if (d0 !== 0) s0 += wv * d0
          if (d1 !== 0) s1 += wv * d1
        }
        dx[xRow0 + i] = s0
        dx[xRow1 + i] = s1
      }
    }
    for (; t < n; t++) {
      const dzRow = t * outWidth
      const xRow = t * inWidth
      let i = 0
      for (; i < inLimit; i += 4) {
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let out = 0; out < outWidth; out++) {
          const d = dz[dzRow + out]!
          if (d === 0) continue
          const wAt = weight + out * inWidth + i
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
        for (let out = 0; out < outWidth; out++) {
          const d = dz[dzRow + out]!
          if (d !== 0) s += w[weight + out * inWidth + i]! * d
        }
        dx[xRow + i] = s
      }
    }
    return dx
  },
}
