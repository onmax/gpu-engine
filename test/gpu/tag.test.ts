import { describe, expect, it } from 'vite-plus/test'
import { tag } from '../../src/heads/tag.ts'
import type { TagHead } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const maxTokens = 48
const head: TagHead = { kind: 'tag', labels: ['amount', 'from', 'to', 'none', 'unit'] }

describe.skipIf(!rig)(`tag WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each([1, 2, maxTokens])('n = %i equals the CPU logits within 1e-5 and decodes the same', async (n) => {
    const inWidth = 20
    const random = testRandom(n * 13)
    const { op, size } = planOp(head, inWidth, { offset: 7 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 2 - 1)
    const cpu = tag.forward(op, w, input, n)
    const gpu = await rig!.run(tag, op, w, input, n, maxTokens)
    expect(gpu.length).toBe(n * head.labels.length)
    let maxDifference = 0
    for (let k = 0; k < cpu.length; k++)
      maxDifference = Math.max(maxDifference, Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0)))
    expect(maxDifference).toBeLessThanOrEqual(1e-5)
    expect(tag.decode(head, gpu, n)).toEqual(tag.decode(head, cpu, n))
  })
})
