import { describe, expect, it } from 'vite-plus/test'
import { dense } from '../../src/layers/dense.ts'
import type { Activation } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const maxTokens = 48
const activations: readonly Activation[] = ['relu', 'tanh', 'none']
const cases = activations.flatMap((activation) => [1, 2, maxTokens].map((n) => [activation, n] as const))

describe.skipIf(!rig)(`dense WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each(cases)('%s with n = %i equals the CPU forward within 1e-5', async (activation, n) => {
    const inWidth = 24
    const random = testRandom(n * 31 + activation.length)
    const { op, size } = planOp(dense, { kind: 'dense', size: 20, activation }, inWidth, { offset: 5 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    // The input buffer holds maxTokens rows; rows past n are noise the pass must not read.
    const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 4 - 2)
    const cpu = dense.forward(op, w, input, n)
    const gpu = await rig!.run(dense, op, w, input, n, maxTokens)
    expect(gpu.length).toBe(n * 20)
    let maxDifference = 0
    for (let k = 0; k < cpu.length; k++)
      maxDifference = Math.max(maxDifference, Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0)))
    expect(maxDifference).toBeLessThanOrEqual(1e-5)
  })
})
