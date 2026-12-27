// Every WGSL pass on more work than 65535 workgroups in one dimension cover (SPEC.md section 9, Dispatch size), against
// the CPU: inputs just past the limit, so each case stays a few million values.

import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { pooled } from '../../src/heads/pooled.ts'
import { scoreRows, scoreWgsl } from '../../src/heads/retrieve.ts'
import { tag } from '../../src/heads/tag.ts'
import type { ForwardOp, OpInput } from '../../src/kit/ops.ts'
import { biScan } from '../../src/layers/biscan.ts'
import { conv } from '../../src/layers/conv.ts'
import { dense } from '../../src/layers/dense.ts'
import { embed } from '../../src/layers/embed.ts'
import { loadModel } from '../../src/runtime/load.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { createProgram } from '../../src/runtime/program.ts'
import type { OpPlan, OpSpec } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights } from '../runtime/model.ts'

const rig = await gpuRig()
const gpu = create([])
/** The most invocations one row of workgroups holds. */
const ROW = 65535 * 64
const width = 128
const n = Math.floor(ROW / width) + 9

function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let largest = 0
  // Math.max keeps a NaN, so a missing or non-finite value fails the comparison.
  for (let k = 0; k < b.length; k++) largest = Math.max(largest, Math.abs((a[k] ?? NaN) - (b[k] ?? NaN)))
  return largest
}

/** Floats spread evenly in [-1, 1), from a table: a seeded draw for each of millions of values is slow. */
const random = testRandom(3)
const noise = Float32Array.from({ length: 4099 }, () => random())
const values = (length: number) => Float32Array.from({ length }, (_, k) => (noise[k % 4099] ?? 0) * 2 - 1)

async function expectEqualsCpu<S extends OpSpec>(
  forward: ForwardOp<S>,
  { op, size }: { readonly op: OpPlan<S>; readonly size: number },
  input: OpInput,
  tokens: number,
): Promise<void> {
  const w = values(size)
  const cpu = forward.forward(op, w, input, tokens)
  expect(maxDifference(await rig!.run(forward, op, w, input, tokens, tokens), cpu)).toBeLessThanOrEqual(1e-5)
}

describe.skipIf(!rig)(`WGSL past 65535 workgroups on ${rig?.adapter ?? 'no adapter'}`, () => {
  it('embed equals the CPU', async () => {
    const layout = { slots: 1, rows: 5, blocks: [] }
    const rows = Int32Array.from({ length: n }, (_, t) => (t % 6) - 1)
    await expectEqualsCpu(embed, planOp({ kind: 'embed', size: width }, 1, { layout }), rows, n)
  })

  it('conv equals the CPU', async () => {
    await expectEqualsCpu(conv, planOp({ kind: 'conv', taps: 3 }, width), values(n * width), n)
  })

  it('dense equals the CPU', async () => {
    const op = planOp({ kind: 'dense', size: width, activation: 'tanh' }, 2)
    await expectEqualsCpu(dense, op, values(n * 2), n)
  })

  it('biScan equals the CPU', async () => {
    await expectEqualsCpu(biScan, planOp({ kind: 'biScan', size: width / 2 }, 1), values(n), n)
  })

  it('the tag head equals the CPU', async () => {
    const labels = Array.from({ length: width }, (_, k) => `label ${k}`)
    await expectEqualsCpu(tag, planOp({ kind: 'tag', labels }, 2), values(n * 2), n)
  })

  // Wider than any real model: a pass with one invocation per channel or output reaches the limit by width alone.
  it.each([
    ['the pool', ROW + 3, 1],
    ['the linear step', 1, ROW + 3],
  ])('%s of a pooled head equals the CPU', async (_name, inWidth, outputs) => {
    const { op, size } = planOp({ kind: 'pooled', outputs }, inWidth)
    const w = values(size)
    // Of millions of channels only the last few count, on both sides of the limit: a float32 sum of all would round.
    if (inWidth > 1) for (let i = 0; i < size; i++) if (i % inWidth < inWidth - 6) w[i] = 0
    const input = values(2 * inWidth)
    const cpu = pooled.forward(op, w, input, 2)
    const program = await createProgram(rig!.device, {
      weights: w,
      ops: [pooled.wgsl(op, { maxTokens: 2, maxWidth: Math.max(inWidth, outputs) })],
      inputLength: input.length,
      scratchLength: 2 * Math.max(inWidth, outputs),
      maxOutputLength: outputs,
    })
    try {
      expect(maxDifference(await program.run(input, 2, outputs), cpu)).toBeLessThanOrEqual(1e-5)
    } finally {
      await program.destroy()
    }
  })

  it('the score step over a table that large equals the CPU', async () => {
    const rows = ROW + 3
    const size = 2
    const table = values(rows * size)
    const query = Float32Array.of(0.75, -0.5)
    const program = await createProgram(rig!.device, {
      weights: table,
      ops: [scoreWgsl(size, rows, 0)],
      inputLength: size,
      scratchLength: rows,
      maxOutputLength: rows,
    })
    try {
      const scores = await program.run(query, 1, rows)
      expect(maxDifference(scores, scoreRows(query, table, rows, size))).toBeLessThanOrEqual(1e-5)
    } finally {
      await program.destroy()
    }
  })

  it('a model runs an input over the limit, and every run after it', async () => {
    const definition = defineModel({
      name: 'over-the-limit',
      input: { kind: 'tokens', max: n, rows: [{ kind: 'hash', buckets: 32, k: 1 }] },
      net: [
        { kind: 'embed', size: width },
        { kind: 'conv', taps: 3 },
      ],
      head: { kind: 'tag', labels: ['a', 'b'] },
      budgets: { brotliBytes: 100_000, macsPerToken: 10_000 },
    })
    const { bytes } = seededWeights(definition, 5)
    const cpu = await loadModel(bytes, { backend: 'cpu' })
    const webgpu = await loadModel(bytes, { backend: 'webgpu', gpu })
    try {
      const long = Array.from({ length: n }, (_, t) => `w${t % 50}`).join(' ')
      for (const text of [long, 'w1 w2 w3', long]) {
        const [cpuError, expected] = await runLogits(cpu, text)
        const [gpuError, got] = await runLogits(webgpu, text)
        expect([cpuError, gpuError]).toEqual([undefined, undefined])
        expect(got!.count).toBe(expected!.count)
        const length = expected!.count * 2
        expect(maxDifference(got!.logits, expected!.logits.subarray(0, length))).toBeLessThanOrEqual(1e-5)
      }
    } finally {
      await Promise.all([cpu.destroy(), webgpu.destroy()])
    }
  })
})
