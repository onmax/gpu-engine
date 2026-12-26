// The shaders of a model for long inputs (SPEC.md section 9, Long inputs) against the CPU. test/gpu/batch.test.ts checks
// their batches and test/gpu/pooled.test.ts their pool near the float32 limit.

import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { pooled } from '../../src/heads/pooled.ts'
import { tag } from '../../src/heads/tag.ts'
import { LONG } from '../../src/kit/long.ts'
import type { ForwardOp } from '../../src/kit/ops.ts'
import { biScan } from '../../src/layers/biscan.ts'
import { dense } from '../../src/layers/dense.ts'
import { loadModel, runLogits } from '../../src/runtime/load.ts'
import type { Activation, OpSpec } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights } from '../runtime/model.ts'

const rig = await gpuRig()
const dawn = create([])
// Around one token per part, uneven parts, and the longest run. The blocks of 4 tokens end inside and at a run's end.
const lengths = [1, 2, 3, 5, 63, 64, 65, 1000, LONG]

function largestDifference(a: Float32Array, b: Float32Array): number {
  let largest = 0
  // Math.max keeps a NaN, so a non-finite output fails the comparison.
  for (const [k, value] of b.entries()) largest = Math.max(largest, Math.abs((a[k] ?? NaN) - value))
  return largest
}

/** Largest difference from the CPU over every length, with weights in ±`scale` and an op that starts at `offset`. */
async function maxDifference<S extends OpSpec>(
  forward: ForwardOp<S>,
  spec: S,
  inWidth: number,
  offset: number,
  scale = 0.5,
): Promise<number> {
  const random = testRandom(inWidth + offset)
  const { op, size } = planOp(spec, inWidth, { offset })
  const w = Float32Array.from({ length: size }, () => (random() * 2 - 1) * scale)
  // Rows past n are noise the passes must not let into a result.
  const input = Float32Array.from({ length: LONG * inWidth }, () => random() * 2 - 1)
  let largest = 0
  for (const n of lengths) {
    const gpu = await rig!.run(forward, op, w, input, n, LONG)
    largest = Math.max(largest, largestDifference(gpu, forward.forward(op, w, input, n)))
  }
  return largest
}

describe.skipIf(!rig)(`WGSL for long inputs on ${rig?.adapter ?? 'no adapter'}`, () => {
  // Widths read as vectors, among them ones that leave a workgroup part empty, then ones that are not.
  const scans = [
    [4, 4, 0],
    [12, 36, 4],
    [128, 64, 8],
    [256, 128, 0],
    [128, 64, 3],
    [128, 66, 0],
    [7, 5, 0],
  ] as const
  it.each(scans)('biScan in %i, size %i at offset %i equals the CPU within 1e-5', async (inWidth, size, offset) => {
    expect(await maxDifference(biScan, { kind: 'biScan', size }, inWidth, offset)).toBeLessThanOrEqual(1e-5)
  })

  const activations: readonly Activation[] = ['relu', 'tanh', 'none']
  const projections = activations.flatMap((activation) => [
    [activation, 32, 36, 4] as const,
    [activation, 32, 36, 5] as const,
    [activation, 32, 34, 4] as const,
    [activation, 30, 36, 4] as const,
  ])
  it.each(projections)(
    'dense %s in %i, size %i at offset %i equals the CPU within 1e-5',
    async (activation, inWidth, size, offset) => {
      expect(await maxDifference(dense, { kind: 'dense', size, activation }, inWidth, offset)).toBeLessThanOrEqual(1e-5)
    },
  )

  it.each([3, 8])('tag with %i labels equals the CPU within 1e-5', async (count) => {
    const labels = Array.from({ length: count }, (_, k) => `label ${k}`)
    expect(await maxDifference(tag, { kind: 'tag', labels }, 64, 0)).toBeLessThanOrEqual(1e-5)
  })

  it.each([5, 128])('pooled over %i channels equals the CPU within 1e-5', async (inWidth) => {
    expect(await maxDifference(pooled, { kind: 'pooled', outputs: 1 }, inWidth, 0)).toBeLessThanOrEqual(1e-5)
  })

  it.each(['tag', 'pooled'])('a whole %s model equals the CPU within 1e-3', async (kind) => {
    const labels = ['a', 'b', 'c']
    const definition = defineModel({
      name: 'long',
      input: { kind: 'tokens', max: LONG, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }] },
      net: [
        { kind: 'embed', size: 32 },
        { kind: 'conv', taps: 5 },
        { kind: 'biScan', size: 16 },
        { kind: 'dense', size: 32, activation: 'tanh' },
      ],
      head: kind === 'tag' ? { kind: 'tag', labels } : { kind: 'pooled', labels },
      budgets: { brotliBytes: 100_000, macsPerToken: 100_000 },
    })
    const { bytes } = seededWeights(definition, 5)
    const cpu = await loadModel(bytes, { backend: 'cpu' })
    const webgpu = await loadModel(bytes, { backend: 'webgpu', gpu: dawn })
    try {
      for (const n of [0, ...lengths]) {
        const text = Array.from({ length: n }, (_, t) => `word${t % 97}`).join(' ')
        const [cpuError, expected] = await runLogits(cpu, text)
        const [gpuError, got] = await runLogits(webgpu, text)
        expect([cpuError, gpuError]).toEqual([undefined, undefined])
        expect(got!.logits.length).toBe(expected!.logits.length)
        expect(largestDifference(got!.logits, expected!.logits)).toBeLessThanOrEqual(1e-3)
        expect(await webgpu.run(text)).toEqual(await cpu.run(text))
      }
    } finally {
      await Promise.all([cpu.destroy(), webgpu.destroy()])
    }
  })
})
