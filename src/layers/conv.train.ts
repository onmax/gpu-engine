// `conv` layer: initialisation and hand-written backward pass.

import type { TrainOp } from '../kit/ops.ts'
import type { ConvLayer } from '../types.ts'
import { convTensors } from './conv.ts'

function cached(cache: Map<string, Float32Array | Int32Array>, name: string): Float32Array | Int32Array {
  const value = cache.get(name)
  if (!value) throw new Error(`conv backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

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
    const half = (taps - 1) / 2
    const { kernel, bias } = convTensors(op)
    const x = cached(cache, 'x')
    const y = cached(cache, 'y')

    // Gradient before tanh, from the stored output.
    const dz = new Float64Array(n * width)
    for (let k = 0; k < n * width; k++) {
      const out = y[k] ?? 0
      dz[k] = (dy[k] ?? 0) * (1 - out * out)
    }

    for (let i = 0; i < width; i++) {
      let biasSum = 0
      for (let t = 0; t < n; t++) biasSum += dz[t * width + i] ?? 0
      grads[bias + i] = (grads[bias + i] ?? 0) + biasSum
      for (let j = 0; j < taps; j++) {
        let sum = 0
        for (let t = Math.max(0, half - j); t < Math.min(n, n + half - j); t++) {
          sum += (dz[t * width + i] ?? 0) * (x[(t + j - half) * width + i] ?? 0)
        }
        const at = kernel + j * width + i
        grads[at] = (grads[at] ?? 0) + sum
      }
    }

    // Input s feeds output t = s - j + h through tap j.
    const dx = new Float32Array(n * width)
    for (let s = 0; s < n; s++) {
      for (let i = 0; i < width; i++) {
        let sum = 0
        for (let j = 0; j < taps; j++) {
          const t = s - j + half
          if (t >= 0 && t < n) sum += (w[kernel + j * width + i] ?? 0) * (dz[t * width + i] ?? 0)
        }
        dx[s * width + i] = sum
      }
    }
    return dx
  },
}
