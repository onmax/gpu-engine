// `conv` layer: initialisation and hand-written backward pass.

import type { TrainOp } from '../kit/ops.ts'
import type { ConvLayer } from '../types.ts'
import { convTensors } from './conv.ts'

function cached(cache: Map<string, Float32Array | Int32Array>, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`conv backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

let convDzScratch = new Float64Array(0)

export const convTrain: TrainOp<ConvLayer> = {
  // The centre tap starts at 1 and the others uniform in [-0.1, 0.1), so a new conv is close to tanh(x) and
  // passes each token through before it learns to mix in its neighbours. Biases start at zero.
  init(op, w, random) {
    const width = op.inWidth
    const { taps } = op.spec
    const { kernel, bias } = convTensors(op)
    const half = (taps - 1) / 2
    for (let j = 0; j < taps; j++) {
      for (let i = 0; i < width; i++) {
        const value = (random() * 2 - 1) * 0.1
        w[kernel + j * width + i] = j === half ? 1 : value
      }
    }
    w.fill(0, bias, bias + width)
  },

  backward(op, w, grads, cache, dy, n) {
    const width = op.inWidth
    const { taps } = op.spec
    const half = (taps - 1) >> 1
    const { kernel, bias } = convTensors(op)
    const x = cached(cache, 'x')
    const y = cached(cache, 'y')
    const total = n * width

    // Gradient before tanh, from the stored output.
    if (convDzScratch.length < total) convDzScratch = new Float64Array(total)
    const dz = convDzScratch
    for (let k = 0; k < total; k++) {
      const out = y[k]!
      dz[k] = dy[k]! * (1 - out * out)
    }

    for (let i = 0; i < width; i++) {
      let biasSum = 0
      for (let t = 0; t < n; t++) biasSum += dz[t * width + i]!
      grads[bias + i] = grads[bias + i]! + biasSum
      for (let j = 0; j < taps; j++) {
        let sum = 0
        const tStart = half > j ? half - j : 0
        const tEnd = n + half - j < n ? n + half - j : n
        const xShift = j - half
        for (let t = tStart; t < tEnd; t++) {
          sum += dz[t * width + i]! * x[(t + xShift) * width + i]!
        }
        const at = kernel + j * width + i
        grads[at] = grads[at]! + sum
      }
    }

    // Input s feeds output t = s - j + h through tap j.
    const dx = new Float32Array(total)
    const widthLimit = width - 3
    for (let s = 0; s < n; s++) {
      const jStart = s + half >= n ? s + half - n + 1 : 0
      const jEnd = s + half + 1 < taps ? s + half + 1 : taps
      const dxBase = s * width
      let i = 0
      for (; i < widthLimit; i += 4) {
        let s0 = 0
        let s1 = 0
        let s2 = 0
        let s3 = 0
        for (let j = jStart; j < jEnd; j++) {
          const kAt = kernel + j * width + i
          const dAt = (s - j + half) * width + i
          s0 += w[kAt]! * dz[dAt]!
          s1 += w[kAt + 1]! * dz[dAt + 1]!
          s2 += w[kAt + 2]! * dz[dAt + 2]!
          s3 += w[kAt + 3]! * dz[dAt + 3]!
        }
        dx[dxBase + i] = s0
        dx[dxBase + i + 1] = s1
        dx[dxBase + i + 2] = s2
        dx[dxBase + i + 3] = s3
      }
      for (; i < width; i++) {
        let sum = 0
        for (let j = jStart; j < jEnd; j++) {
          sum += w[kernel + j * width + i]! * dz[(s - j + half) * width + i]!
        }
        dx[dxBase + i] = sum
      }
    }
    return dx
  },
}
