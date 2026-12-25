// The retrieve head on WGSL: the tower's head op and the score step against their CPU forward passes, then a whole
// retrieve model through `loadModel` on WebGPU against the CPU backend (software adapter here: Mesa lavapipe).

import { create } from 'webgpu'
import { describe, expect, it, vi } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { retrieve, scoreRows, scoreWgsl } from '../../src/heads/retrieve.ts'
import { createProgram } from '../../src/runtime/program.ts'
import { loadModel, runLogits } from '../../src/runtime/load.ts'
import type { Model, RetrieveHead, TableRow } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights } from '../runtime/model.ts'

const rig = await gpuRig()
// The entry point a Node host passes as `gpu`. Kept referenced: Dawn crashes when its instance is collected.
const gpu = create([])
const maxTokens = 48

function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let largest = 0
  for (let k = 0; k < Math.max(a.length, b.length); k++)
    largest = Math.max(largest, Math.abs((a[k] ?? 0) - (b[k] ?? 0)))
  return largest
}

describe.skipIf(!rig)(`retrieve WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  it.each([
    [1, 4],
    [20, 16],
    [130, 12],
  ])('the score step over %i rows of size %i equals the CPU scores within 1e-5', async (rows, size) => {
    const random = testRandom(rows * 7 + size)
    const offset = 5
    const parameters = Float32Array.from({ length: offset + rows * size }, () => random() * 2 - 1)
    const table = parameters.subarray(offset)
    const query = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const program = await createProgram(rig!.device, {
      weights: parameters,
      ops: [scoreWgsl(size, rows, offset)],
      inputLength: size,
      scratchLength: rows,
      maxOutputLength: rows,
    })
    try {
      const gpuScores = await program.run(query, 1, rows)
      expect(maxDifference(gpuScores, scoreRows(query, table, rows, size))).toBeLessThanOrEqual(1e-5)
    } finally {
      await program.destroy()
    }
  })

  it.each([1, 2, maxTokens])('the head op (pool, linear to size) for n = %i equals the CPU within 1e-5', async (n) => {
    const head: RetrieveHead = { kind: 'retrieve', size: 12 }
    const inWidth = 20
    const random = testRandom(n * 3 + 1)
    const { op, size } = planOp(head, inWidth, { offset: 5 })
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 2 - 1)
    const cpu = retrieve.forward(op, w, input, n)
    const out = (await rig!.run(retrieve, op, w, input, n, maxTokens)).subarray(0, op.outWidth)
    expect(maxDifference(out, cpu)).toBeLessThanOrEqual(1e-5)
  })

  describe('a whole retrieve model through loadModel', () => {
    const definition = defineModel({
      name: 'gpu-retrieve',
      input: { kind: 'tokens', max: 4, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }] },
      net: [
        { kind: 'embed', size: 16 },
        { kind: 'conv', taps: 3 },
        { kind: 'biScan', size: 8 },
        { kind: 'dense', size: 16, activation: 'tanh' },
      ],
      head: { kind: 'retrieve', size: 16 },
      quant: { kind: 'int6', qatFrom: 0.7 },
      budgets: { brotliBytes: 50_000, macsPerToken: 50_000 },
    })
    const { bytes } = seededWeights(definition, 6)
    const words = ['open', 'save', 'file', 'dark', 'mode', 'new', 'tab', 'zoom', 'in', 'out', 'print', 'é', '?']
    const random = testRandom(21)
    const pick = () => words[Math.floor(random() * words.length)] ?? ''
    const phrase = (length: number) => Array.from({ length }, pick).join(' ')
    // 100 rows: more than one workgroup, and more scores than the model's scratch buffers hold (4 * 16 floats).
    const table: TableRow[] = Array.from({ length: 100 }, (_, index) => ({
      id: `command-${index}`,
      text: phrase(1 + (index % 6)),
    }))
    const inputs = ['', 'open', ...Array.from({ length: 28 }, (_, index) => phrase(1 + (index % 7)))]

    it('scores 30 inputs against 100 rows within 1e-3 of the CPU and ranks them the same', async () => {
      const cpu = await loadModel(bytes, { backend: 'cpu', definition, table })
      const webgpu = await loadModel(bytes, { backend: 'webgpu', definition, gpu, table })
      expect(webgpu.inspect().backend).toBe('webgpu')
      let largest = 0
      for (const input of inputs) {
        const [cpuError, cpuRaw] = await runLogits(cpu, input)
        const [gpuError, gpuRaw] = await runLogits(webgpu, input)
        if (cpuError || gpuError) throw new Error(`${cpuError?.code ?? gpuError?.code}`)
        expect(gpuRaw.logits).toHaveLength(100)
        largest = Math.max(largest, maxDifference(gpuRaw.logits, cpuRaw.logits))
        const [, cpuRanking] = await cpu.run(input)
        const [, gpuRanking] = await webgpu.run(input)
        for (const limit of [1, 10, 99, 101]) {
          expect(await webgpu.run(input, { limit })).toEqual([undefined, gpuRanking?.slice(0, limit)])
        }
        // Rows whose scores differ by less than the tolerance may swap; the top score must match.
        expect(gpuRanking?.[0]?.score).toBeCloseTo(cpuRanking?.[0]?.score ?? Number.NaN, 3)
        const gpuOrder = gpuRanking?.map((match) => cpuRaw.logits[table.findIndex((row) => row.id === match.id)] ?? 0)
        for (let k = 1; k < (gpuOrder?.length ?? 0); k++) {
          expect((gpuOrder?.[k - 1] ?? 0) - (gpuOrder?.[k] ?? 0)).toBeGreaterThanOrEqual(-1e-3)
        }
      }
      expect(largest).toBeLessThanOrEqual(1e-3)
    })

    it('fails the start on a device lost during the sliced encode, like one lost before the load', async () => {
      const adapter = await gpu.requestAdapter()
      const device = await adapter!.requestDevice()
      // Texts of its own, so no live model has the rows and the encode yields.
      const fresh = table.map(({ id, text }) => ({ id, text: `lost ${text}` }))
      // The clock moves 5 ms on each reading, so the encode has a pause to yield at on any machine.
      let now = 0
      const clock = vi.spyOn(performance, 'now').mockImplementation(() => (now += 5))
      let model: Model
      try {
        const loading = loadModel(bytes, { backend: 'webgpu', device, table: fresh })
        device.destroy()
        model = await loading
      } finally {
        clock.mockRestore()
      }
      const lost = await loadModel(bytes, { backend: 'webgpu', device, table: fresh })
      expect((await model.run('open'))[0]?.code).toBe('RUN_GPU_FAILED')
      expect(model.inspect()).toEqual(lost.inspect())
    })

    it('scores rows taken from a live model bitwise as that model does, also after it is destroyed', async () => {
      const first = await loadModel(bytes, { backend: 'webgpu', gpu, table })
      const [error, encoded] = await runLogits(first, 'open the file')
      if (error) throw new Error(error.message)
      const again = await loadModel(bytes, { backend: 'webgpu', gpu, table: structuredClone(table) })
      const longer = await loadModel(bytes, {
        backend: 'webgpu',
        gpu,
        table: [{ id: 'first', text: 'a row inserted first' }, ...table],
      })
      await first.destroy()
      const [againError, same] = await runLogits(again, 'open the file')
      const [longerError, shifted] = await runLogits(longer, 'open the file')
      if (againError || longerError) throw new Error(`${againError?.message ?? longerError?.message}`)
      expect(same.logits).toEqual(encoded.logits)
      expect(shifted.logits.subarray(1)).toEqual(encoded.logits)
      await again.destroy()
      await longer.destroy()
    })

    it('returns RUN_TABLE_MISSING on WebGPU without a table, and never throws', async () => {
      const model = await loadModel(bytes, { backend: 'webgpu', gpu })
      expect((await model.run('open'))[0]?.code).toBe('RUN_TABLE_MISSING')
    })
  })
})
