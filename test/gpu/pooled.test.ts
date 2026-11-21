import { describe, expect, it } from 'vite-plus/test'
import { pooled } from '../../src/heads/pooled.ts'
import type { PooledClassHead, PooledValuesHead } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const maxTokens = 48
const classHead: PooledClassHead = { kind: 'pooled', labels: ['question', 'request', 'statement', 'other'] }
const valuesHead: PooledValuesHead = { kind: 'pooled', outputs: 3 }

/** The largest absolute difference between the first `length` values of two arrays. */
function maxDifference(a: Float32Array, b: Float32Array, length: number): number {
  let largest = 0
  for (let k = 0; k < length; k++) largest = Math.max(largest, Math.abs((a[k] ?? 0) - (b[k] ?? 0)))
  return largest
}

describe.skipIf(!rig)(`pooled WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  // The rig reads back `n * outWidth` floats; a pooled head writes its `outWidth` logits first.
  describe.each([
    ['class', classHead],
    ['values', valuesHead],
  ] as const)('%s head', (_form, head) => {
    it.each([1, 2, maxTokens])('n = %i equals the CPU logits within 1e-5 and decodes the same', async (n) => {
      const inWidth = 20
      const random = testRandom(n * 17 + inWidth)
      const { op, size } = planOp(head, inWidth, { offset: 5 })
      const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
      const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 2 - 1)
      const cpu = pooled.forward(op, w, input, n)
      const gpu = (await rig!.run(pooled, op, w, input, n, maxTokens)).subarray(0, op.outWidth)
      expect(maxDifference(gpu, cpu, op.outWidth)).toBeLessThanOrEqual(1e-5)
      const decoded = pooled.decode(head, gpu, n)
      if (typeof decoded === 'string') expect(decoded).toBe(pooled.decode(head, cpu, n))
      else expect(maxDifference(Float32Array.from(decoded), cpu, op.outWidth)).toBeLessThanOrEqual(1e-5)
    })
  })

  it('a one-token model, whose buffers cannot hold the pooled vector, runs one linear pass and equals the CPU', async () => {
    const inWidth = 6
    const random = testRandom(5)
    const { op, size } = planOp(classHead, inWidth)
    expect(pooled.wgsl(op, { maxTokens: 1, maxWidth: inWidth }).map((pass) => pass.label)).toEqual([
      'pooled 0 one token',
    ])
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const input = Float32Array.from({ length: inWidth }, () => random() * 2 - 1)
    const cpu = pooled.forward(op, w, input, 1)
    const gpu = await rig!.run(pooled, op, w, input, 1, 1)
    expect(maxDifference(gpu, cpu, op.outWidth)).toBeLessThanOrEqual(1e-5)
  })
})
