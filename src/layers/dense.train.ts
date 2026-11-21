// `dense` layer: initialisation and hand-written backward pass.

import type { TrainOp } from '../kit/ops.ts'
import type { DenseLayer } from '../types.ts'
import { denseTensors } from './dense.ts'

function cached(cache: Map<string, Float32Array | Int32Array>, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`dense backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

export const denseTrain: TrainOp<DenseLayer> = {
  // Uniform: He for relu, Glorot for tanh and none. Biases start at zero.
  init(op, w, random) {
    const { inWidth, outWidth } = op
    const { weight, bias } = denseTensors(op)
    const limit = Math.sqrt(op.spec.activation === 'relu' ? 6 / inWidth : 6 / (inWidth + outWidth))
    for (let k = 0; k < outWidth * inWidth; k++) w[weight + k] = (random() * 2 - 1) * limit
    w.fill(0, bias, bias + outWidth)
  },

  backward(op, w, grads, cache, dy, n) {
    const { inWidth, outWidth } = op
    const { activation } = op.spec
    const { weight, bias } = denseTensors(op)
    const x = cached(cache, 'x')
    const y = cached(cache, 'y')

    // Gradient before the activation, from the stored output.
    const dz = new Float64Array(n * outWidth)
    for (let k = 0; k < n * outWidth; k++) {
      const out = y[k] ?? 0
      const slope = activation === 'relu' ? (out > 0 ? 1 : 0) : activation === 'tanh' ? 1 - out * out : 1
      dz[k] = (dy[k] ?? 0) * slope
    }

    for (let o = 0; o < outWidth; o++) {
      let biasSum = 0
      for (let t = 0; t < n; t++) biasSum += dz[t * outWidth + o] ?? 0
      grads[bias + o] = (grads[bias + o] ?? 0) + biasSum
      const wRow = weight + o * inWidth
      for (let i = 0; i < inWidth; i++) {
        let sum = 0
        for (let t = 0; t < n; t++) sum += (dz[t * outWidth + o] ?? 0) * (x[t * inWidth + i] ?? 0)
        grads[wRow + i] = (grads[wRow + i] ?? 0) + sum
      }
    }

    const dx = new Float32Array(n * inWidth)
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < inWidth; i++) {
        let sum = 0
        for (let o = 0; o < outWidth; o++) sum += (w[weight + o * inWidth + i] ?? 0) * (dz[t * outWidth + o] ?? 0)
        dx[t * inWidth + i] = sum
      }
    }
    return dx
  },
}
