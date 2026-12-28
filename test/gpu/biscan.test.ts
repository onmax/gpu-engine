import { describe, expect, it } from 'vite-plus/test'
import { biScan } from '../../src/layers/biscan.ts'
import { createProgram } from '../../src/runtime/program.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()

/** Largest difference between the WGSL output and the CPU forward for `n` of `maxTokens` tokens. */
async function maxDifference(shape: {
  readonly inWidth: number
  readonly size: number
  readonly n: number
  readonly maxTokens: number
  readonly scale: number
}): Promise<number> {
  const { inWidth, size, n, maxTokens, scale } = shape
  const random = testRandom(n * 17 + scale)
  const { op, size: length } = planOp({ kind: 'biScan', size }, inWidth, { offset: 3 })
  const w = Float32Array.from({ length }, () => (random() * 2 - 1) * scale)
  // The input buffer holds maxTokens rows; rows past n are noise the pass must not read.
  const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 2 - 1)
  const cpu = biScan.forward(op, w, input, n)
  const gpu = await rig!.run(biScan, op, w, input, n, maxTokens)
  expect(gpu.length).toBe(n * 2 * size)
  let largest = 0
  // Math.max keeps a NaN, so a non-finite output fails the comparison.
  for (let k = 0; k < cpu.length; k++) largest = Math.max(largest, Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0)))
  return largest
}

const maxTokens = 48
const cases = [1, 2, maxTokens].flatMap(
  (n) =>
    [
      [n, 1.0],
      [n, 3.0],
    ] as const,
)
// One channel, odd widths, an output wider and narrower than the input, and widths past one workgroup of 64.
const shapes = [
  [1, 1],
  [7, 5],
  [3, 33],
  [33, 17],
  [100, 8],
  [96, 48],
  [128, 64],
  [192, 96],
  [256, 128],
] as const
const wideCases = shapes.flatMap(([inWidth, size]) => [1, 2, 256].map((n) => [inWidth, size, n] as const))

describe.skipIf(!rig)(`biScan WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each([0, 1, 2, 127, 128, 129, 192, 257, 511, 512, 4095])('handles chunk boundaries at n = %i', async (n) => {
    for (const size of [1, 3, 7, 8, 9, 32, 64]) {
      expect(await maxDifference({ inWidth: 8, size, n, maxTokens: 4096, scale: 0.5 })).toBeLessThanOrEqual(1e-5)
    }
  })

  it('keeps the incoming state across chunks for gates close to one', async () => {
    const n = 65_537
    const { op } = planOp({ kind: 'biScan', size: 1 }, 1)
    const w = new Float32Array([0, 8, 0, 1, 0, 8, 0, 1])
    const x = new Float32Array(n)
    const cpu = biScan.forward(op, w, x, n)
    const gpu = await rig!.run(biScan, op, w, x, n, n)
    let largest = 0
    for (const [k, value] of cpu.entries()) largest = Math.max(largest, Math.abs(gpu[k]! - value))
    // Separate float32 multiplies and adds drift by 4.83e-5 here. Resetting at the first chunk loses over 0.3.
    expect(largest).toBeLessThanOrEqual(1e-4)
  })

  it.each(cases)('n = %i with weights in ±%d equals the CPU forward within 1e-5', async (n, scale) => {
    expect(await maxDifference({ inWidth: 12, size: 10, n, maxTokens, scale })).toBeLessThanOrEqual(1e-5)
  })

  it.each(wideCases)('in %i, size %i, n = %i equals the CPU forward within 1e-5', async (inWidth, size, n) => {
    expect(await maxDifference({ inWidth, size, n, maxTokens: 256, scale: 0.5 })).toBeLessThanOrEqual(1e-5)
  })

  it('equals the CPU forward when the tokens need more than 65535 workgroups', async () => {
    const shape = { inWidth: 1, size: 64, n: 33_000, maxTokens: 33_000, scale: 1 }
    expect(await maxDifference(shape)).toBeLessThanOrEqual(1e-5)
  })

  it('gives each run its own result when runs of different lengths share the buffers', async () => {
    const random = testRandom(5)
    const { op, size } = planOp({ kind: 'biScan', size: 9 }, 6)
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const passes = biScan.wgsl(op, { maxTokens, maxWidth: op.outWidth })
    const length = maxTokens * op.outWidth
    const program = await createProgram(rig!.device, {
      weights: w,
      ops: [passes],
      inputLength: maxTokens * op.inWidth,
      scratchLength: length,
      maxOutputLength: length,
    })
    try {
      const runs = Array.from({ length: 32 }, (_, i) => {
        const n = [maxTokens, 0, 1, 17][i % 4] ?? 0
        const x = Float32Array.from({ length: n * op.inWidth }, () => random() * 2 - 1)
        return { cpu: biScan.forward(op, w, x, n), gpu: program.run(x, n, n * op.outWidth) }
      })
      for (const { cpu, gpu } of runs) {
        const got = await gpu
        expect(got.length).toBe(cpu.length)
        for (const [k, value] of cpu.entries()) expect(Math.abs((got[k] ?? NaN) - value)).toBeLessThanOrEqual(1e-5)
      }
    } finally {
      await program.destroy()
    }
  })
})
