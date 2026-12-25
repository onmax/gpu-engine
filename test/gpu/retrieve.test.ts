// The retrieve head on WGSL: the tower's head op and the score step against their CPU forward passes, then a whole
// retrieve model through `loadModel` on WebGPU against the CPU backend (software adapter here: Mesa lavapipe).

import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { retrieve, scoreRows, scoreWgsl } from '../../src/heads/retrieve.ts'
import { createProgram } from '../../src/runtime/program.ts'
import { loadModel, replaceTable, runLogits } from '../../src/runtime/load.ts'
import type { ModelDefinition, RetrieveHead, TableRow } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights, wideModel } from '../runtime/model.ts'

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

/** Waits one macrotask. */
const task = () => new Promise((resolve) => setTimeout(resolve, 0))

/** A promise and the function that settles it. */
function deferred<T>() {
  const settle: { with?: (value: T) => void } = {}
  const promise = new Promise<T>((resolve) => {
    settle.with = resolve
  })
  return { promise, resolve: (value: T) => settle.with?.(value) }
}

/**
 * A real device whose live buffers are counted, whose shaders stop compiling while `broken` is set, whose readbacks
 * wait for `held`, and which reports its loss when `lose` is called.
 */
async function watchedDevice() {
  const adapter = await gpu.requestAdapter()
  if (!adapter) throw new Error('no adapter')
  const device = await adapter.requestDevice()
  const watch: { live: number; broken: boolean; held?: Promise<void>; shaders: number; checking: number } = {
    live: 0,
    broken: false,
    shaders: 0,
    checking: 0,
  }
  const loss = deferred<GPUDeviceLostInfo>()
  const lose = () => {
    device.destroy()
    void device.lost.then(loss.resolve)
  }
  const createBuffer = (descriptor: GPUBufferDescriptor): GPUBuffer => {
    const buffer = device.createBuffer(descriptor)
    const free = buffer.destroy.bind(buffer)
    const map = buffer.mapAsync.bind(buffer)
    buffer.mapAsync = async (...range) => {
      await map(...range)
      await watch.held
      return undefined
    }
    let open = true
    watch.live += 1
    buffer.destroy = () => {
      if (open) watch.live -= 1
      open = false
      return free()
    }
    return buffer
  }
  /** Counts a compile check in `checking` until it settles. */
  const checked = async <T>(check: Promise<T>): Promise<T> => {
    watch.checking += 1
    try {
      return await check
    } finally {
      watch.checking -= 1
    }
  }
  const createShaderModule = (descriptor: GPUShaderModuleDescriptor): GPUShaderModule => {
    const module = device.createShaderModule(watch.broken ? { ...descriptor, code: 'fn main( {' } : descriptor)
    const info = module.getCompilationInfo.bind(module)
    module.getCompilationInfo = () => checked(info())
    watch.shaders += 1
    return module
  }
  const popErrorScope = () => checked(device.popErrorScope())
  const proxy = new Proxy(device, {
    get(target, key) {
      if (key === 'createBuffer') return createBuffer
      if (key === 'createShaderModule') return createShaderModule
      if (key === 'popErrorScope') return popErrorScope
      if (key === 'lost') return loss.promise
      const value: unknown = Reflect.get(target, key, target)
      return typeof value === 'function' ? value.bind(target) : value
    },
  })
  return { device, proxy, watch, lose, lost: loss.promise }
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
        // Rows whose scores differ by less than the tolerance may swap; the top score must match.
        expect(gpuRanking?.[0]?.score).toBeCloseTo(cpuRanking?.[0]?.score ?? Number.NaN, 3)
        const gpuOrder = gpuRanking?.map((match) => cpuRaw.logits[table.findIndex((row) => row.id === match.id)] ?? 0)
        for (let k = 1; k < (gpuOrder?.length ?? 0); k++) {
          expect((gpuOrder?.[k - 1] ?? 0) - (gpuOrder?.[k] ?? 0)).toBeGreaterThanOrEqual(-1e-3)
        }
      }
      expect(largest).toBeLessThanOrEqual(1e-3)
    })

    describe('replaceTable', () => {
      const shorter = [...table.slice(3, 60).toReversed(), { id: 'new', text: 'print new tab' }]

      it('answers exactly like a fresh load after rows are added, removed and reordered', async () => {
        const model = await loadModel(bytes, { backend: 'webgpu', gpu, table: table.slice(0, 1) })
        for (const rows of [table, shorter, table.slice(4, 5), table.toReversed()]) {
          expect(await replaceTable(model, rows)).toEqual([undefined, undefined])
          const fresh = await loadModel(bytes, { backend: 'webgpu', gpu, table: rows })
          for (const input of inputs.slice(0, 8)) expect(await model.run(input)).toEqual(await fresh.run(input))
          await fresh.destroy()
        }
        await model.destroy()
      })

      it('splits 50 overlapping runs between two replacements by call order', async () => {
        const model = await loadModel(bytes, { backend: 'webgpu', gpu, table })
        const tables = [table, shorter, table.slice(0, 7)]
        const batch = (count: number) =>
          Array.from({ length: count }, (_, k) => model.run(inputs[k % inputs.length] ?? ''))
        const old = batch(20)
        const first = replaceTable(model, shorter)
        const middle = batch(20)
        const bad = replaceTable(model, [])
        const last = replaceTable(model, table.slice(0, 7))
        const latest = batch(10)
        expect(await first).toEqual([undefined, undefined])
        expect((await bad)[0]?.code).toBe('RUN_TABLE_MISSING')
        expect(await last).toEqual([undefined, undefined])
        for (const [index, runs] of [old, middle, latest].entries()) {
          const fresh = await loadModel(bytes, { backend: 'webgpu', gpu, table: tables[index] ?? [] })
          for (const [k, run] of runs.entries()) {
            expect(await run).toEqual(await fresh.run(inputs[k % inputs.length] ?? ''))
          }
          await fresh.destroy()
        }
        await model.destroy()
      })

      it('frees every buffer of the tables it replaced, over 100 replacements', async () => {
        const { device, proxy, watch } = await watchedDevice()
        const model = await loadModel(bytes, { backend: 'webgpu', device: proxy, table })
        await model.run('open')
        const held = watch.live
        for (let round = 0; round < 100; round++) {
          const [error] = await replaceTable(model, round % 2 === 0 ? shorter : table)
          expect(error).toBeUndefined()
          await model.run('open')
          expect(watch.live).toBe(held)
        }
        await model.destroy()
        expect(watch.live).toBe(0)
        device.destroy()
      })

      it('keeps the old table, for the runs already waiting too, when the new program does not compile', async () => {
        const { device, proxy, watch } = await watchedDevice()
        const model = await loadModel(bytes, { backend: 'webgpu', device: proxy, table })
        const expected = await model.run('open file')
        const held = watch.live
        watch.broken = true
        const replaced = replaceTable(model, shorter)
        const waiting = model.run('open file')
        expect((await replaced)[0]?.code).toBe('RUN_GPU_FAILED')
        expect(await waiting).toEqual(expected)
        expect(watch.live).toBe(held)
        watch.broken = false
        expect(await replaceTable(model, shorter)).toEqual([undefined, undefined])
        expect((await model.run('open file'))[1]).toHaveLength(shorter.length)
        await model.destroy()
        device.destroy()
      })

      it('gives both backends of an auto model the new table', async () => {
        const wide: ModelDefinition = { ...wideModel, head: { kind: 'retrieve', size: 2 } }
        const file = seededWeights(wide, 3).bytes
        const model = await loadModel(file, { backend: 'auto', gpu, table })
        const fresh = await loadModel(file, { backend: 'auto', gpu, table: shorter })
        const replaced = replaceTable(model, shorter)
        for (const [input, backend] of [
          ['open file', 'cpu'],
          ['open '.repeat(1024), 'webgpu'],
        ] as const) {
          const answer = await model.run(input)
          expect(model.inspect().backend).toBe(backend)
          expect(answer[1]).toHaveLength(shorter.length)
          expect(answer).toEqual(await fresh.run(input))
        }
        expect(await replaced).toEqual([undefined, undefined])
        await fresh.destroy()
        await model.destroy()
      })

      it('is stopped by a destroy called right after it, and every run called before still answers', async () => {
        const model = await loadModel(bytes, { backend: 'webgpu', gpu, table })
        const old = model.run('open')
        const replaced = replaceTable(model, shorter)
        const next = model.run('open')
        const ended = model.destroy()
        expect((await replaced)[0]?.code).toBe('RUN_MODEL_DESTROYED')
        expect((await old)[1]).toHaveLength(table.length)
        expect(await next).toEqual(await old)
        await ended
        expect((await replaceTable(model, table))[0]?.code).toBe('RUN_MODEL_DESTROYED')
        expect((await model.run('open'))[0]?.code).toBe('RUN_MODEL_DESTROYED')
      })

      it('is stopped by a destroy called while it waits for 20 overlapping runs', async () => {
        const { device, proxy, watch } = await watchedDevice()
        const hold = deferred<void>()
        const model = await loadModel(bytes, { backend: 'webgpu', device: proxy, table })
        const expected = await model.run('open file')
        watch.held = hold.promise
        const { shaders } = watch
        const old = Array.from({ length: 20 }, () => model.run('open file'))
        const replaced = replaceTable(model, shorter)
        const next = model.run('open file')
        while (watch.shaders === shaders) await task()
        // The 16 runs in flight hold their readbacks, so every check that is left to settle is the new program's.
        for (let turn = 0; turn < 20; turn++) await task()
        const ended = model.destroy()
        hold.resolve()
        expect((await replaced)[0]?.code).toBe('RUN_MODEL_DESTROYED')
        for (const run of [...old, next]) expect(await run).toEqual(expected)
        await ended
        expect(watch.live).toBe(0)
        device.destroy()
      })

      it('keeps the old table when the device is lost while the runs called before finish', async () => {
        const wide: ModelDefinition = { ...wideModel, head: { kind: 'retrieve', size: 2 } }
        const { proxy, watch, lose, lost } = await watchedDevice()
        const hold = deferred<void>()
        const model = await loadModel(seededWeights(wide, 3).bytes, { backend: 'auto', device: proxy, table })
        const expected = await model.run('open file')
        watch.held = hold.promise
        const { shaders } = watch
        const old = model.run('open '.repeat(1024))
        const replaced = replaceTable(model, shorter)
        // Once every check of the new program has settled, and a task later, the replacement waits only for the held run.
        while (watch.shaders === shaders || watch.checking > 0) await task()
        await task()
        lose()
        await lost
        hold.resolve()
        expect((await replaced)[0]?.code).toBe('RUN_GPU_FAILED')
        expect((await old)[0]?.code).toBe('RUN_GPU_FAILED')
        expect(await model.run('open file')).toEqual(expected)
        await model.destroy()
        expect(watch.live).toBe(0)
      })

      it('returns RUN_GPU_FAILED on a lost device, before or during the call', async () => {
        const { device } = await watchedDevice()
        const model = await loadModel(bytes, { backend: 'webgpu', device: device, table })
        const during = replaceTable(model, shorter)
        device.destroy()
        expect((await during)[0]?.code).toBe('RUN_GPU_FAILED')
        await device.lost
        expect((await replaceTable(model, shorter))[0]?.code).toBe('RUN_GPU_FAILED')
        expect((await model.run('open'))[0]?.code).toBe('RUN_GPU_FAILED')
        await model.destroy()
      })
    })

    it('returns RUN_TABLE_MISSING on WebGPU without a table, and never throws', async () => {
      const model = await loadModel(bytes, { backend: 'webgpu', gpu })
      expect((await model.run('open'))[0]?.code).toBe('RUN_TABLE_MISSING')
    })
  })
})
