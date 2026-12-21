import type { DenseLayer, TagHead } from '../types.ts'
import type { OpCache, TrainOp } from './ops.ts'
import { projectionTensors } from './projection.ts'

function cached(cache: OpCache, kind: string, name: string) {
  const value = cache.get(name)
  if (!value) throw new Error(`${kind} backward needs '${name}' in the cache; run forward with a cache first`)
  return value
}

// Each synchronous pass clears this scratch row as it writes out the gradients.
let rowSum = new Float64Array(0)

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

    // Tag logits already have the gradient before activation. Dense recovers it from the stored output.
    let dz: Float32Array | Float64Array = dy
    if (spec.kind === 'dense') {
      const { activation } = spec
      const y = cached(cache, spec.kind, 'y')
      dz = new Float64Array(n * outWidth)
      for (let k = 0; k < n * outWidth; k++) {
        const out = y[k] ?? 0
        const slope = activation === 'relu' ? (out > 0 ? 1 : 0) : activation === 'tanh' ? 1 - out * out : 1
        dz[k] = (dy[k] ?? 0) * slope
      }
    }

    // Read x and w one row at a time. Sum in doubles, rounding only when writing to grads or dx.
    if (rowSum.length < inWidth) rowSum = new Float64Array(inWidth)
    const row = rowSum
    for (let o = 0; o < outWidth; o++) {
      let biasSum = 0
      for (let t = 0; t < n; t++) {
        const d = dz[t * outWidth + o] ?? 0
        biasSum += d
        for (let i = 0; i < inWidth; i++) row[i] = row[i]! + d * (x[t * inWidth + i] ?? 0)
      }
      grads[bias + o] = (grads[bias + o] ?? 0) + biasSum
      const wRow = weight + o * inWidth
      for (let i = 0; i < inWidth; i++) {
        grads[wRow + i] = (grads[wRow + i] ?? 0) + row[i]!
        row[i] = 0
      }
    }

    const dx = new Float32Array(n * inWidth)
    for (let t = 0; t < n; t++) {
      for (let o = 0; o < outWidth; o++) {
        const d = dz[t * outWidth + o] ?? 0
        const wRow = weight + o * inWidth
        for (let i = 0; i < inWidth; i++) row[i] = row[i]! + (w[wRow + i] ?? 0) * d
      }
      for (let i = 0; i < inWidth; i++) {
        dx[t * inWidth + i] = row[i]!
        row[i] = 0
      }
    }
    return dx
  },
}
