import { describe, expect, it } from 'vite-plus/test'
import { biScan } from '../../src/layers/biscan.ts'
import { planOp } from '../helpers/gradcheck.ts'

// WebGPU's default `maxComputeWorkgroupsPerDimension`, and the workgroup size of both passes.
const MAX_WORKGROUPS = 65535
const WORKGROUP = 64

describe('biScan WGSL dispatch', () => {
  it.each([
    [1, 1],
    [1, 17],
    [10, 48],
    [128, 256],
    // The last token count that fits one row of workgroups, then the first that does not.
    [32, MAX_WORKGROUPS],
    [32, MAX_WORKGROUPS + 1],
    [64, 200_000],
  ])('size %i and %i tokens: covers every value within the default limits', (size, n) => {
    const { op } = planOp({ kind: 'biScan', size }, 3)
    const passes = biScan.wgsl(op, { maxTokens: n, maxWidth: op.outWidth })
    expect(passes.map((pass) => pass.label)).toEqual(['biScan 0 project', 'biScan 0 scan'])
    const [project, scan] = passes.map((pass) => pass.dispatch(n, 1))
    for (const dispatch of [project!, scan!]) {
      for (const count of dispatch) expect(count).toBeLessThanOrEqual(MAX_WORKGROUPS)
    }
    const [x, y] = project!
    expect(x * y * WORKGROUP).toBeGreaterThanOrEqual(n * op.outWidth)
    // A second row starts where a full first row ends, so a row before the last must be full.
    if (y > 1) expect(x).toBe(MAX_WORKGROUPS)
    expect(scan![0] * WORKGROUP).toBeGreaterThanOrEqual(op.outWidth)
  })

  it('projects nothing for an empty input', () => {
    const { op } = planOp({ kind: 'biScan', size: 10 }, 3)
    const [project] = biScan.wgsl(op, { maxTokens: 48, maxWidth: op.outWidth })
    const [x, y, z] = project!.dispatch(0, 1)
    expect(x * y * z).toBe(0)
  })
})
