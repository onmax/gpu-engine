// The dispatch size of every WGSL pass that ships (SPEC.md section 9, Dispatch size). test/gpu/dispatch.test.ts runs
// them over the limit.

import { describe, expect, it } from 'vite-plus/test'
import { headForwardOps } from '../../src/heads/index.ts'
import { scoreWgsl } from '../../src/heads/retrieve.ts'
import { workgroups } from '../../src/kit/dispatch.ts'
import { LONG } from '../../src/kit/long.ts'
import type { WgslIo, WgslPass } from '../../src/kit/ops.ts'
import { forwardOps } from '../../src/layers/index.ts'
import { planOp } from '../helpers/gradcheck.ts'

// WebGPU's default `maxComputeWorkgroupsPerDimension`, and the workgroup size of every pass.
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
function expectCovers(pass: WgslPass | undefined, n: number, invocations: number, runs: number): void {
  const [x, y, z] = pass!.dispatch(n, runs)
  for (const size of [x, y, z]) expect(size).toBeLessThanOrEqual(MAX_WORKGROUPS)
  expect(x * y * WORKGROUP).toBeGreaterThanOrEqual(invocations)
  // A second row starts where a full first row ends, so a row before the last must be full, and no row is spare.
  expect(y).toBe(Math.ceil(invocations / ROW))
  if (y > 1) expect(x).toBe(MAX_WORKGROUPS)
  else expect(x).toBe(Math.ceil(invocations / WORKGROUP))
}

/** The code of every pass that has a version for long inputs, and of the linear step of the head. */
const codeOf = (maxTokens: number) =>
  [
    ...forwardOps.biScan.wgsl(planOp({ kind: 'biScan', size: 8 }, 16).op, { maxTokens, maxWidth: 16 }),
    ...forwardOps.dense.wgsl(planOp({ kind: 'dense', size: 8, activation: 'tanh' }, 16).op, {
      maxTokens,
      maxWidth: 16,
    }),
    ...headForwardOps.pooled.wgsl(planOp({ kind: 'pooled', outputs: 1 }, 16).op, { maxTokens, maxWidth: 16 }),
  ].map((pass) => pass.code)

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
      expectCovers(passOf(width, { maxTokens: 48, maxWidth: width }), n, n * width, 1)
    }
    // A run of no tokens dispatches nothing.
    expect(passOf(20, { maxTokens: 48, maxWidth: 20 })!.dispatch(0, 1)).toContain(0)
    // The runs of a batch are one stretch of tokens.
    expect(passOf(20, { maxTokens: 48, maxWidth: 20 })!.dispatch(48 * 7, 7)).toEqual(workgroups(48 * 7 * 20))
  })

  // What the shaders of a model for long inputs dispatch: whole blocks of 8 by 8 invocations, each 4 tokens by 4
  // outputs of one matrix, and one workgroup per channel.
  it('the passes for long inputs cover every token and channel within the default limits', () => {
    for (const [width, n] of [
      [8, 1],
      [8, 33],
      [64, 65_536],
      [256, 131_072],
      [8, 4_194_304],
    ] as const) {
      const io = { maxTokens: n + LONG, maxWidth: width }
      const [project, scan] = forwardOps.biScan.wgsl(planOp({ kind: 'biScan', size: width / 2 }, width).op, io)
      const [layer] = forwardOps.dense.wgsl(planOp({ kind: 'dense', size: width, activation: 'tanh' }, width).op, io)
      const [pool] = headForwardOps.pooled.wgsl(planOp({ kind: 'pooled', outputs: 1 }, width).op, io)
      const tiles = (outputs: number) => Math.ceil(n / 32) * Math.ceil(outputs / 32) * WORKGROUP
      expectCovers(project, n, 4 * tiles(width / 2), 1)
      expectCovers(layer, n, tiles(width), 1)
      for (const runs of [1, 3]) {
        expectCovers(scan, n * runs, width * WORKGROUP, runs)
        expectCovers(pool, n * runs, width * WORKGROUP, runs)
      }
    }
  })

  it('gives a model the shaders for long inputs from its `input.max` alone', () => {
    expect(codeOf(LONG - 1)).toEqual(codeOf(2))
    expect(codeOf(LONG)).toEqual(codeOf(65_536))
    const same = codeOf(LONG).map((code, k) => code === codeOf(2)[k])
    // Only the linear step of the head, which runs once, stays as it is.
    expect(same).toEqual([false, false, false, false, true])
  })

  it.each(perRun)('%s covers every channel or row of every run within the default limits', (_name, passOf) => {
    for (const width of [2, 64, 130, ROW, ROW + 2, 2 * ROW + 2]) {
      for (const runs of [1, 3, 16_384]) {
        const pass = passOf(width)
        expectCovers(pass, runs * 4, width, runs)
        expect(pass!.dispatch(runs * 4, runs)[2]).toBe(runs)
      }
    }
  })
})
