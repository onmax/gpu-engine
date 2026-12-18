import { describe, expect, it } from 'vite-plus/test'
import { conv } from '../../src/layers/conv.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const maxTokens = 48
const cases = [1, 3, 5, 7].flatMap((taps) => [1, 2, maxTokens].map((n) => [taps, n] as const))

describe.skipIf(!rig)(`conv WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each(cases)('%i taps with n = %i equals the CPU forward within 1e-5', async (taps, n) => {
    const width = 20
    const random = testRandom(n * 31 + taps)
    const { op, size } = planOp({ kind: 'conv', taps }, width, { offset: 5 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    // The input buffer holds maxTokens rows; rows past n are noise the pass must not read, even through the taps.
    const input = Float32Array.from({ length: maxTokens * width }, () => random() * 4 - 2)
    const cpu = conv.forward(op, w, input, n)
    const gpu = await rig!.run(conv, op, w, input, n, maxTokens)
    expect(gpu.length).toBe(n * width)
    let maxDifference = 0
    for (let k = 0; k < cpu.length; k++)
      maxDifference = Math.max(maxDifference, Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0)))
    expect(maxDifference).toBeLessThanOrEqual(1e-5)
  })
})
