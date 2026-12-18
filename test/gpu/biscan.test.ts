import { describe, expect, it } from 'vite-plus/test'
import { biScan } from '../../src/layers/biscan.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const maxTokens = 48
const cases = [1, 2, maxTokens].flatMap(
  (n) =>
    [
      [n, 1.0],
      [n, 3.0],
    ] as const,
)

describe.skipIf(!rig)(`biScan WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each(cases)('n = %i with weights in ±%d equals the CPU forward within 1e-5', async (n, scale) => {
    const inWidth = 12
    const random = testRandom(n * 17 + scale)
    const { op, size } = planOp({ kind: 'biScan', size: 10 }, inWidth, { offset: 3 })
    const w = Float32Array.from({ length: size }, () => (random() * 2 - 1) * scale)
    // The input buffer holds maxTokens rows; rows past n are noise the pass must not read.
    const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 2 - 1)
    const cpu = biScan.forward(op, w, input, n)
    const gpu = await rig!.run(biScan, op, w, input, n, maxTokens)
    expect(gpu.length).toBe(n * 20)
    let maxDifference = 0
    for (let k = 0; k < cpu.length; k++)
      maxDifference = Math.max(maxDifference, Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0)))
    expect(maxDifference).toBeLessThanOrEqual(1e-5)
  })
})
