// The dispatch size of every WGSL pass that ships (SPEC.md section 9, Dispatch size). test/gpu/dispatch.test.ts runs
// them over the limit.

import { describe, expect, it } from 'vite-plus/test'
import { headForwardOps } from '../../src/heads/index.ts'
import { scoreWgsl } from '../../src/heads/retrieve.ts'
import { workgroups } from '../../src/kit/dispatch.ts'
import type { WgslIo, WgslPass } from '../../src/kit/ops.ts'
import { forwardOps } from '../../src/layers/index.ts'
import { planOp } from '../helpers/gradcheck.ts'

// WebGPU's default `maxComputeWorkgroupsPerDimension`, and the default workgroup size.
const MAX_WORKGROUPS = 65535
const WORKGROUP = 64
/** The most invocations one row of workgroups holds. */
const ROW = MAX_WORKGROUPS * WORKGROUP

const layout = { slots: 1, rows: 4, blocks: [] }

/** Every pass whose invocations are `n` tokens times a width: the width and the passes. */
const perToken: readonly (readonly [string, (width: number, io: WgslIo) => WgslPass | undefined])[] = [
  ['embed', (size, io) => forwardOps.embed.wgsl(planOp({ kind: 'embed', size }, 1, { layout }).op, io)[0]],
  ['conv', (width, io) => forwardOps.conv.wgsl(planOp({ kind: 'conv', taps: 3 }, width).op, io)[0]],
  ['biScan project', (width, io) => forwardOps.biScan.wgsl(planOp({ kind: 'biScan', size: width / 2 }, 3).op, io)[0]],
  ['dense', (size, io) => forwardOps.dense.wgsl(planOp({ kind: 'dense', size, activation: 'tanh' }, 3).op, io)[0]],
  [
    'tag',
    (width, io) => {
      const labels = Array.from({ length: width }, (_, k) => `label ${k}`)
      return headForwardOps.tag.wgsl(planOp({ kind: 'tag', labels }, 3).op, io)[0]
    },
  ],
]

/** Every pass with a fixed count of invocations per run: the passes for that count. */
const perRun: readonly (readonly [string, (width: number) => WgslPass | undefined])[] = [
  [
    'biScan scan',
    (width) =>
      forwardOps.biScan.wgsl(planOp({ kind: 'biScan', size: width / 2 }, 1).op, { maxTokens: 4, maxWidth: width })[1],
  ],
  [
    'pooled pool',
    (width) =>
      headForwardOps.pooled.wgsl(planOp({ kind: 'pooled', outputs: 1 }, width).op, {
        maxTokens: 4,
        maxWidth: width,
      })[0],
  ],
  [
    'pooled linear',
    (width) =>
      headForwardOps.pooled.wgsl(planOp({ kind: 'pooled', outputs: width }, 1).op, {
        maxTokens: 4,
        maxWidth: width,
      })[1],
  ],
  [
    'pooled one token',
    (width) =>
      headForwardOps.pooled.wgsl(planOp({ kind: 'pooled', outputs: width }, width).op, {
        maxTokens: 1,
        maxWidth: width,
      })[0],
  ],
  [
    'retrieve linear',
    (width) =>
      headForwardOps.retrieve.wgsl(planOp({ kind: 'retrieve', size: width }, 1).op, {
        maxTokens: 4,
        maxWidth: width,
      })[1],
  ],
  ['retrieve score', (rows) => scoreWgsl(1, rows, 0)[0]],
]

/** The dispatch covers the invocations of each of `count` runs, with every dimension within the limit. */
function expectCovers(
  pass: WgslPass | undefined,
  n: number,
  invocations: number,
  runs: number,
  width = WORKGROUP,
): void {
  const [x, y, z] = pass!.dispatch(n, runs)
  for (const size of [x, y, z]) expect(size).toBeLessThanOrEqual(MAX_WORKGROUPS)
  expect(x * y * width).toBeGreaterThanOrEqual(invocations)
  // A second row starts where a full first row ends, so a row before the last must be full, and no row is spare.
  expect(y).toBe(Math.ceil(invocations / (MAX_WORKGROUPS * width)))
  if (y > 1) expect(x).toBe(MAX_WORKGROUPS)
  else expect(x).toBe(Math.ceil(invocations / width))
}

describe('WGSL dispatch', () => {
  it.each(perToken)('%s covers every token within the default limits', (_name, passOf) => {
    // The last token count that fits one row of workgroups, the first that does not, and the longest inputs.
    for (const [width, n] of [
      [2, 1],
      [20, 48],
      [64, MAX_WORKGROUPS],
      [64, MAX_WORKGROUPS + 1],
      [128, 32_760],
      [128, 32_769],
      [256, 16_385],
      [256, 131_072],
      [2, 16_777_216],
    ] as const) {
      expectCovers(passOf(width, { maxTokens: n, maxWidth: width }), n, n * width, 1)
    }
    // A run of no tokens dispatches nothing.
    expect(passOf(20, { maxTokens: 48, maxWidth: 20 })!.dispatch(0, 1)).toContain(0)
    // The runs of a batch are one stretch of tokens.
    expect(passOf(20, { maxTokens: 48, maxWidth: 20 })!.dispatch(48 * 7, 7)).toEqual(workgroups(48 * 7 * 20))
  })

  it.each(perRun)('%s covers every channel or row of every run within the default limits', (_name, passOf) => {
    for (const width of [2, 64, 130, ROW, ROW + 2, 2 * ROW + 2]) {
      for (const runs of [1, 3, 16_384]) {
        const pass = passOf(width)
        expectCovers(pass, runs * 4, width, runs, _name === 'pooled pool' || _name === 'biScan scan' ? 8 : WORKGROUP)
        expect(pass!.dispatch(runs * 4, runs)[2]).toBe(runs)
      }
    }
  })
})
