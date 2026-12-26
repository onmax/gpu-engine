// When an `auto` model opens WebGPU (SPEC.md section 9, Backend rules): at the first run that needs it, once. The
// WebGPU backend is a fake whose opening the test settles by hand; test/gpu/model.test.ts opens a real one.

import { beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { diagnostic } from '../../src/load-errors.ts'
import { plan } from '../../src/kit/plan.ts'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, AUTO_WEBGPU_MIN_MACS } from '../../src/runtime/auto.ts'
import { loadModel } from '../../src/runtime/load.ts'
import type { FeatureRows, RunResult } from '../../src/types.ts'
import { seededWeights, wideModel } from './model.ts'

type Opened = RunResult<{ readonly backend: object; readonly where: string }>

const fake = vi.hoisted(() => ({ openWebGpuTarget: vi.fn<(...args: unknown[]) => Promise<unknown>>() }))
vi.mock('../../src/runtime/webgpu.ts', () => fake)

const { bytes } = seededWeights(wideModel)
const perToken = plan(wideModel).macsPerToken
const from = Math.ceil(AUTO_WEBGPU_HARDWARE_MIN_MACS / perToken)
const apple = { vendor: 'apple', architecture: 'metal-3' }
const llvmpipe = { vendor: 'mesa', description: 'llvmpipe' }

function textOf(tokens: number): string {
  return Array.from({ length: tokens }, () => 'one').join(' ')
}

/** Settles once everything already queued has run. */
const settled = () => new Promise((resolve) => setTimeout(resolve, 0))

/** A backend that tags every token `b`, and what was called on it, in order. */
function fakeBackend() {
  const calls: string[] = []
  const backend = {
    adapter: 'apple metal-3',
    run: vi.fn((rows: FeatureRows): Promise<RunResult<Float32Array>> => {
      calls.push(`run ${rows.count}`)
      return Promise.resolve([undefined, Float32Array.from({ length: rows.count * 2 }, (_, index) => index % 2)])
    }),
    destroy: vi.fn(() => {
      calls.push('destroy')
      return Promise.resolve()
    }),
  }
  return { backend, calls }
}

async function autoModel(info: object = apple) {
  const requestAdapter = vi.fn<() => Promise<object | null>>(() => Promise.resolve({ info }))
  const model = await loadModel(bytes, { backend: 'auto', gpu: { requestAdapter } })
  return { model, requestAdapter }
}

const tags = (tag: string, tokens: number) => [undefined, Array.from({ length: tokens }, () => tag)]

describe('auto opens WebGPU at the first run that needs it', () => {
  let settle: (opened: Opened) => void
  beforeEach(() => {
    fake.openWebGpuTarget.mockReset().mockImplementation(
      () =>
        new Promise((resolve) => {
          settle = resolve
        }),
    )
  })

  it('requests nothing at load or for shorter runs, and says so', async () => {
    const { model, requestAdapter } = await autoModel()
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('WebGPU is not open yet') })
    expect((await model.run(textOf(from - 1)))[0]).toBeUndefined()
    expect(model.inspect().reason).toContain(`* ${from - 1} tokens`)
    await model.destroy()
    expect(requestAdapter).not.toHaveBeenCalled()
    expect(fake.openWebGpuTarget).not.toHaveBeenCalled()
  })

  it('makes long runs wait for one opening and run in call order, while short runs answer', async () => {
    const { model, requestAdapter } = await autoModel()
    const { backend, calls } = fakeBackend()
    const results: string[] = []
    const run = async (tokens: number) => {
      const result = await model.run(textOf(tokens))
      results.push(`${tokens} ${result[0]?.code ?? 'ok'}`)
      return result
    }
    const first = run(from)
    await settled()
    const second = run(from + 1)
    expect(model.inspect().reason).toContain('WebGPU is not open yet')
    const cpu = await loadModel(bytes, { backend: 'cpu' })
    expect(await run(3)).toEqual(await cpu.run(textOf(3)))
    expect(results).toEqual(['3 ok'])
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('* 3 tokens') })

    settle([undefined, { backend, where: 'apple metal-3' }])
    expect(await first).toEqual(tags('b', from))
    expect(await second).toEqual(tags('b', from + 1))
    expect(calls).toEqual([`run ${from}`, `run ${from + 1}`])
    // The run of 3 tokens started last, so its choice is still the one reported.
    expect(model.inspect().reason).toContain('* 3 tokens')
    expect(await run(from + 2)).toEqual(tags('b', from + 2))
    expect(model.inspect()).toMatchObject({ backend: 'webgpu', reason: expect.stringContaining(`* ${from + 2} `) })
    expect(requestAdapter).toHaveBeenCalledTimes(1)
    expect(fake.openWebGpuTarget).toHaveBeenCalledTimes(1)
  })

  it('reports the choice of the last long run that waited', async () => {
    const { model } = await autoModel()
    const runs = [model.run(textOf(from)), model.run(textOf(from + 1))]
    await vi.waitUntil(() => fake.openWebGpuTarget.mock.calls.length > 0)
    settle([undefined, { backend: fakeBackend().backend, where: 'apple metal-3' }])
    await Promise.all(runs)
    expect(model.inspect()).toMatchObject({ backend: 'webgpu', reason: expect.stringContaining(`* ${from + 1} `) })
  })

  it('answers short runs while the adapter request never settles', async () => {
    const requestAdapter = vi.fn(() => new Promise<null>(() => {}))
    const model = await loadModel(bytes, { backend: 'auto', gpu: { requestAdapter } })
    let answered = false
    void model.run(textOf(from)).then(() => {
      answered = true
      return undefined
    })
    expect((await model.run('one two'))[1]).toHaveLength(2)
    await settled()
    expect(answered).toBe(false)
    expect(requestAdapter).toHaveBeenCalledTimes(1)
  })

  it('frees the backend after the run when requestAdapter calls destroy synchronously', async () => {
    const { model, requestAdapter } = await autoModel()
    const { backend, calls } = fakeBackend()
    let destroying: Promise<void> | undefined
    requestAdapter.mockImplementation(() => {
      destroying = model.destroy()
      return Promise.resolve({ info: apple })
    })
    fake.openWebGpuTarget.mockResolvedValue([undefined, { backend, where: 'apple metal-3' }])
    expect(await model.run(textOf(from))).toEqual(tags('b', from))
    await destroying
    expect(calls).toEqual([`run ${from}`, 'destroy'])
  })

  it('destroy during the opening lets the runs already called finish, then frees the backend', async () => {
    const { model } = await autoModel()
    const { backend, calls } = fakeBackend()
    const runs = [model.run(textOf(from)), model.run(textOf(from + 1))]
    const destroying = [model.destroy(), model.destroy()]
    expect((await model.run('one'))[0]?.code).toBe('RUN_MODEL_DESTROYED')
    await vi.waitUntil(() => fake.openWebGpuTarget.mock.calls.length > 0)
    expect(calls).toEqual([])
    settle([undefined, { backend, where: 'apple metal-3' }])
    await Promise.all(destroying)
    expect(calls.slice(0, 3)).toEqual([`run ${from}`, `run ${from + 1}`, 'destroy'])
    expect(await Promise.all(runs)).toEqual([tags('b', from), tags('b', from + 1)])
  })

  it('destroy during an opening that fails resolves, and the runs finish on the CPU', async () => {
    const { model } = await autoModel()
    const run = model.run(textOf(from))
    const destroying = model.destroy()
    await vi.waitUntil(() => fake.openWebGpuTarget.mock.calls.length > 0)
    settle([diagnostic('RUN_GPU_FAILED', 'refused'), undefined])
    await destroying
    expect(await run).toEqual(await (await loadModel(bytes, { backend: 'cpu' })).run(textOf(from)))
  })

  it.each([
    ['there is no adapter', () => Promise.resolve(null), '"no WebGPU adapter": RUN_BACKEND_UNAVAILABLE: the WebGPU'],
    ['the adapter request fails', () => Promise.reject(new Error('blocked')), 'requestAdapter failed: blocked'],
    [
      'WebGPU fails to start',
      () => Promise.resolve({ info: apple }),
      '"WebGPU failed to start": RUN_GPU_FAILED: refused',
    ],
    [
      'the opening throws',
      () => Promise.resolve({ info: apple, bad: true }),
      '"WebGPU failed to start": RUN_FAILED: bug',
    ],
  ])('stays on the CPU without trying again when %s', async (name, answer, reason) => {
    fake.openWebGpuTarget.mockImplementation(() =>
      name === 'the opening throws'
        ? Promise.reject(new Error('bug'))
        : Promise.resolve([diagnostic('RUN_GPU_FAILED', 'refused'), undefined]),
    )
    const requestAdapter = vi.fn<() => Promise<object | null>>(answer)
    const model = await loadModel(bytes, { backend: 'auto', gpu: { requestAdapter } })
    expect(requestAdapter).not.toHaveBeenCalled()
    const cpu = await loadModel(bytes, { backend: 'cpu' })
    const inputs = [textOf(from), textOf(2), textOf(from + 1)]
    const expected = await Promise.all(inputs.map((input) => cpu.run(input)))
    expect(await Promise.all(inputs.map((input) => model.run(input)))).toEqual(expected)
    expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining(reason) })
    const { reason: before } = model.inspect()
    expect(await Promise.all(inputs.map((input) => model.run(input)))).toEqual(expected)
    expect(model.inspect().reason).toBe(before)
    expect(requestAdapter).toHaveBeenCalledTimes(1)
    expect(fake.openWebGpuTarget.mock.calls.length).toBeLessThanOrEqual(1)
    await model.destroy()
  })

  it('takes the threshold of the adapter it finds for every later run', async () => {
    const { model } = await autoModel(llvmpipe)
    const { backend, calls } = fakeBackend()
    fake.openWebGpuTarget.mockImplementation(() => Promise.resolve([undefined, { backend, where: 'mesa llvmpipe' }]))
    const software = Math.ceil(AUTO_WEBGPU_MIN_MACS / perToken)
    for (const tokens of [from, software - 1]) {
      expect((await model.run(textOf(tokens)))[0]).toBeUndefined()
      expect(model.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('AUTO_WEBGPU_MIN_MACS') })
    }
    expect(calls).toEqual([])
    expect(await model.run(textOf(software))).toEqual(tags('b', software))
    expect(model.inspect().backend).toBe('webgpu')
  })

  it('does not corrupt feature rows of a waiting long run when short CPU runs overlap', async () => {
    const { model } = await autoModel()
    const seen: Int32Array[] = []
    const backend = {
      adapter: 'apple metal-3',
      run: vi.fn((rows: FeatureRows): Promise<RunResult<Float32Array>> => {
        seen.push(rows.rows.slice(0, rows.count * rows.slots))
        return Promise.resolve([undefined, Float32Array.from({ length: rows.count * 2 }, (_, index) => index % 2)])
      }),
      destroy: vi.fn(() => Promise.resolve()),
    }
    const letters = 'abcdefghijklmnopqrstuvwxyz'
    const wordAt = (i: number) => `${letters[Math.floor(i / 26) % 26]}${letters[i % 26]}`
    const longText = Array.from({ length: from }, (_, i) => `alpha${wordAt(i)}`).join(' ')
    const waiting = model.run(longText)
    await settled()
    // Interleave several short CPU runs with distinct words that write to the reusable rows buffer.
    const cpu = await loadModel(bytes, { backend: 'cpu' })
    for (const short of ['beta gamma delta', 'zeta eta theta iota', 'omega']) {
      expect(await model.run(short)).toEqual(await cpu.run(short))
    }
    settle([undefined, { backend, where: 'apple metal-3' }])
    expect(await waiting).toEqual(tags('b', from))
    expect(seen).toHaveLength(1)
    // Verify the GPU received the exact feature rows of `longText`, untouched by the short runs.
    const { featurize } = await import('../../src/kit/featurize.ts')
    const expected = featurize(wideModel.input, longText)
    expect(seen[0]).toEqual(expected.rows.slice(0, expected.count * expected.slots))
    await model.destroy()
    await cpu.destroy()
  })

  it('keeps distinct feature rows when a waiting long run falls back to CPU after overlapping short runs', async () => {
    const { model } = await autoModel()
    const longText = Array.from({ length: from }, (_, i) => `longword${i}`).join(' ')
    const waiting = model.run(longText)
    await settled()
    const cpu = await loadModel(bytes, { backend: 'cpu' })
    expect(await model.run('short one two three')).toEqual(await cpu.run('short one two three'))
    settle([diagnostic('RUN_GPU_FAILED', 'refused'), undefined])
    const expectedLong = await (await loadModel(bytes, { backend: 'cpu' })).run(longText)
    expect(await waiting).toEqual(expectedLong)
    await model.destroy()
    await cpu.destroy()
  })
})
