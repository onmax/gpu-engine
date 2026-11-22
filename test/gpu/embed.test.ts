import { describe, expect, it } from 'vite-plus/test'
import { features } from '../../src/define.ts'
import { rowLayout } from '../../src/kit/featurize.ts'
import { embed } from '../../src/layers/embed.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const maxTokens = 48
const layout = rowLayout(
  features.tokens({
    max: maxTokens,
    rows: [features.shape(), features.hash({ buckets: 64, k: 3 }), features.flag({ name: 'name' })],
  }),
)

describe.skipIf(!rig)(`embed WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each([1, 2, maxTokens])('n = %i equals the CPU forward within 1e-5', async (n) => {
    const random = testRandom(n * 17 + 1)
    const { op, size } = planOp({ kind: 'embed', size: 20 }, layout.slots, { layout, offset: 5 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    // Random rows with about one slot in four empty, so rows repeat across tokens. The buffer holds maxTokens
    // tokens; rows past n are noise the pass must not read.
    const rows = Int32Array.from({ length: maxTokens * layout.slots }, () =>
      random() < 0.25 ? -1 : Math.floor(random() * layout.rows),
    )
    const cpu = embed.forward(op, w, rows, n)
    const gpu = await rig!.run(embed, op, w, rows, n, maxTokens)
    expect(gpu.length).toBe(n * 20)
    let maxDifference = 0
    for (let k = 0; k < cpu.length; k++)
      maxDifference = Math.max(maxDifference, Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0)))
    expect(maxDifference).toBeLessThanOrEqual(1e-5)
  })
})
