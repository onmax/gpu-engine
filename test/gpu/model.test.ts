// The whole-model WebGPU pipeline against the CPU runtime (SPEC.md section 9), on the adapter the rig finds
// (in CI and on this repository's machines: Mesa lavapipe, a software adapter).

import { create } from 'webgpu'
import { describe, expect, it, vi } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { forwardOps } from '../../src/layers/index.ts'
import { headForwardOps } from '../../src/heads/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import type { ForwardOp } from '../../src/kit/ops.ts'
import { plan } from '../../src/kit/plan.ts'
import { tokenize } from '../../src/kit/tokenize.ts'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, AUTO_WEBGPU_MIN_MACS, chooseBackend } from '../../src/runtime/auto.ts'
import { thresholdFor } from '../../src/runtime/adapter.ts'
import { availability } from '../../src/runtime/availability.ts'
import { loadModel } from '../../src/runtime/load.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { MAX_RUNS_IN_FLIGHT } from '../../src/runtime/program.ts'
import { createWebGpuBackend, createWebGpuBackendOn } from '../../src/runtime/webgpu.ts'
import type { DenseLayer, Model, ModelInput } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'
import { seededWeights } from '../runtime/model.ts'

// An injected threshold between one token and `input.max` tokens of this model, so `auto` takes both branches.
vi.mock('../../src/runtime/auto.ts', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../src/runtime/auto.ts')>()),
  AUTO_WEBGPU_MIN_MACS: 30_000,
  AUTO_WEBGPU_HARDWARE_MIN_MACS: 30_000,
}))

const rig = await gpuRig()
// WebGPU buffer usage flags, inlined: Node has no `GPUBufferUsage` global. MAP_READ with STORAGE is invalid.
const MAP_READ = 0x0001
const STORAGE = 0x0080

/** The class name of a popped scope's error, or null when the scope caught none. */
function nameOf(error: GPUError | null): string | null {
  return error === null ? null : error.constructor.name
}
// The entry point a Node host passes as `gpu`. Kept referenced: Dawn crashes when its instance is collected.
const gpu = create([])

const definition = defineModel({
  name: 'gpu-tag',
  input: {
    kind: 'tokens',
    max: 64,
    rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }, { kind: 'flag', name: 'unit' }],
  },
  net: [
    { kind: 'embed', size: 24 },
    { kind: 'conv', taps: 5 },
    { kind: 'biScan', size: 16 },
    { kind: 'dense', size: 24, activation: 'tanh' },
  ],
  head: { kind: 'tag', labels: ['amount', 'from', 'to', 'none', 'unit'] },
  quant: { kind: 'int6', qatFrom: 0.7 },
  budgets: { brotliBytes: 50_000, macsPerToken: 50_000 },
})
const modelPlan = plan(definition)
const { weights, bytes } = seededWeights(definition, 3)

const words = ['how', 'many', 'feet', 'in', 'miles', 'kg', 'to', 'pounds', 'Litre', 'into', 'cups', 'é', 'naïve']
const marks = ['12', '3.5', '?', ',', '-', '1000']

/** Random inputs: empty, one token, past `max`, punctuation, Unicode, and flags on half of them. */
function randomInputs(count: number, seed: number): ModelInput[] {
  const random = testRandom(seed)
  const pick = (list: readonly string[]) => list[Math.floor(random() * list.length)] ?? ''
  const inputs: ModelInput[] = ['', 'feet']
  while (inputs.length < count) {
    const length = Math.floor(random() * (modelPlan.maxTokens + 12))
    const text = Array.from({ length }, () => (random() < 0.7 ? pick(words) : pick(marks))).join(' ')
    if (random() < 0.5) {
      inputs.push(text)
      continue
    }
    const unit = tokenize(text).map(() => random() < 0.3)
    inputs.push({ text, flags: { unit } })
  }
  return inputs
}

function maxDifference(a: Float32Array, b: Float32Array): number {
  let max = 0
  for (let k = 0; k < a.length; k++) max = Math.max(max, Math.abs((a[k] ?? 0) - (b[k] ?? 0)))
  return max
}

async function logits(model: Model, input: ModelInput): Promise<Float32Array> {
  const [error, raw] = await runLogits(model, input)
  if (error) throw new Error(`${error.code}: ${error.message}`)
  return raw.logits
}

describe.skipIf(!rig)(`whole tag model on WebGPU, ${rig?.adapter ?? 'no adapter'}`, () => {
  it('matches the CPU decoded output on 50 random inputs, logits within 1e-3', async () => {
    const cpu = await loadModel(bytes, { backend: 'cpu', definition })
    const webgpu = await loadModel(bytes, { backend: 'webgpu', definition, gpu })
    expect(webgpu.inspect()).toMatchObject({
      backend: 'webgpu',
      reason: `backend 'webgpu' was requested, running on ${rig?.adapter}`,
      bytes: bytes.byteLength,
      macs: modelPlan.macsPerToken,
    })
    let worst = 0
    for (const input of randomInputs(50, 11)) {
      const [cpuError, cpuTags] = await cpu.run(input)
      const [gpuError, gpuTags] = await webgpu.run(input)
      expect(cpuError).toBeUndefined()
      expect(gpuError).toBeUndefined()
      expect(gpuTags).toEqual(cpuTags)
      const cpuLogits = await logits(cpu, input)
      const gpuLogits = await logits(webgpu, input)
      expect(gpuLogits.length).toBe(cpuLogits.length)
      worst = Math.max(worst, maxDifference(cpuLogits, gpuLogits))
    }
    expect(worst).toBeLessThanOrEqual(1e-3)
  })

  it('runs a pooled model, a head this file names nowhere else, with the CPU result', async () => {
    const pooledDefinition = defineModel({
      ...definition,
      name: 'gpu-pooled',
      head: { kind: 'pooled', labels: ['question', 'request', 'statement'] },
    })
    const pooledBytes = seededWeights(pooledDefinition, 4).bytes
    const cpu = await loadModel(pooledBytes, { backend: 'cpu', definition: pooledDefinition })
    const webgpu = await loadModel(pooledBytes, { backend: 'webgpu', definition: pooledDefinition, gpu })
    expect(webgpu.inspect().backend).toBe('webgpu')
    for (const input of randomInputs(20, 17)) {
      const [error, label] = await webgpu.run(input)
      expect(error).toBeUndefined()
      expect(label).toBe((await cpu.run(input))[1])
      expect(maxDifference(await logits(cpu, input), await logits(webgpu, input))).toBeLessThanOrEqual(1e-3)
    }
  })

  it('runs a pooled values model on WebGPU with the CPU numbers within 1e-3', async () => {
    const valuesDefinition = defineModel({
      ...definition,
      name: 'gpu-pooled-values',
      head: { kind: 'pooled', outputs: 3 },
    })
    const valuesBytes = seededWeights(valuesDefinition, 6).bytes
    const cpu = await loadModel(valuesBytes, { backend: 'cpu', definition: valuesDefinition })
    const webgpu = await loadModel(valuesBytes, { backend: 'webgpu', definition: valuesDefinition, gpu })
    expect(webgpu.inspect().backend).toBe('webgpu')
    for (const input of randomInputs(20, 19)) {
      const [cpuError, cpuValues] = await cpu.run(input)
      const [gpuError, gpuValues] = await webgpu.run(input)
      expect(cpuError).toBeUndefined()
      expect(gpuError).toBeUndefined()
      expect(gpuValues).toHaveLength(3)
      expect(maxDifference(Float32Array.from(gpuValues ?? []), Float32Array.from(cpuValues ?? []))).toBeLessThanOrEqual(
        1e-3,
      )
    }
  })

  it('gives every concurrent run the result it gives when the runs go one at a time', async () => {
    const inputs = randomInputs(24, 23)
    for (const backend of ['webgpu', 'auto'] as const) {
      const model = await loadModel(bytes, { backend, definition, gpu })
      const sequential = []
      for (const input of inputs) sequential.push(await runLogits(model, input))
      const concurrent = await Promise.all(inputs.map((input) => runLogits(model, input)))
      expect(concurrent).toEqual(sequential)
      const tags = await Promise.all(inputs.map((input) => model.run(input)))
      const cpu = await loadModel(bytes, { backend: 'cpu', definition })
      expect(tags).toEqual(await Promise.all(inputs.map((input) => cpu.run(input))))
      await model.destroy()
    }
  })

  it('gives 100 overlapping runs, more than the runs in flight, the bitwise logits of the runs alone', async () => {
    const inputs = randomInputs(100, 29)
    expect(inputs.length).toBeGreaterThan(2 * MAX_RUNS_IN_FLIGHT)
    const model = await loadModel(bytes, { backend: 'webgpu', definition, gpu })
    const alone = []
    for (const input of inputs) alone.push(await logits(model, input))
    const overlapping = await Promise.all(inputs.map((input) => logits(model, input)))
    for (const [k, got] of overlapping.entries()) {
      const expected = alone[k] ?? new Float32Array()
      expect(new Uint32Array(got.buffer)).toEqual(new Uint32Array(expected.buffer))
    }
    await model.destroy()
  })

  it('fails only the invalid runs among many in flight', async () => {
    const brokenAt = 7
    const sometimes: ForwardOp<DenseLayer> = {
      ...forwardOps.dense,
      wgsl: (op, io) =>
        forwardOps.dense.wgsl(op, io).map((pass) => ({
          ...pass,
          dispatch: (n, count) => (n / count === brokenAt ? ([1 << 20, 1, 1] as const) : pass.dispatch(n, count)),
        })),
    }
    const ops = { layers: { ...forwardOps, dense: sometimes }, heads: headForwardOps }
    const [loadError, backend] = await createWebGpuBackend(gpu, modelPlan, weights, ops)
    if (loadError) throw new Error(loadError.message)
    const inputs = Array.from({ length: 40 }, (_, k) =>
      featurize(
        modelPlan.definition.input,
        Array.from({ length: 1 + (k % 10) }, (_unused, t) => words[(k + t) % words.length]).join(' '),
      ),
    )
    const [, healthy] = await createWebGpuBackend(gpu, modelPlan, weights)
    const results = await Promise.all(inputs.map((rows) => backend.run(rows)))
    for (const [k, [error, data]] of results.entries()) {
      const rows = inputs[k]
      if (rows === undefined || healthy === undefined) throw new Error('no input')
      if (rows.count === brokenAt) {
        expect(error).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('validation') })
      } else {
        expect(error).toBeUndefined()
        expect(data).toEqual((await healthy.run(rows))[1])
      }
    }
    await backend.destroy()
    await healthy?.destroy()
  })

  it('destroy waits for every overlapping run, also the ones that wait for a place', async () => {
    const model = await loadModel(bytes, { backend: 'webgpu', definition, gpu })
    const inputs = randomInputs(3 * MAX_RUNS_IN_FLIGHT, 31)
    let settled = 0
    const runs = inputs.map(async (input) => {
      const result = await model.run(input)
      settled += 1
      return result
    })
    await model.destroy()
    expect(settled).toBe(inputs.length)
    for (const [error] of await Promise.all(runs)) expect(error).toBeUndefined()
  })

  it('settles every overlapping run with RUN_GPU_FAILED when the device is lost under them', async () => {
    const adapter = await gpu.requestAdapter()
    if (!adapter) throw new Error('no adapter')
    const device = await adapter.requestDevice()
    const model = await loadModel(bytes, { backend: 'webgpu', definition, device })
    const runs = randomInputs(3 * MAX_RUNS_IN_FLIGHT, 37).map((input) => model.run(input))
    device.destroy()
    const failed = (await Promise.all(runs)).filter(([error]) => error?.code === 'RUN_GPU_FAILED')
    // Runs read back before the loss may succeed; the ones still waiting for a place cannot.
    expect(failed.length).toBeGreaterThanOrEqual(2 * MAX_RUNS_IN_FLIGHT)
    await model.destroy()
  })

  it('destroy frees the model: every later run returns RUN_MODEL_DESTROYED, runs already started finish', async () => {
    for (const backend of ['webgpu', 'auto', 'cpu'] as const) {
      const model = await loadModel(bytes, { backend, definition, gpu })
      const started = model.run('12 kg to pounds')
      const destroyed = model.destroy()
      const [error, data] = await model.run('12 kg to pounds')
      expect(data).toBeUndefined()
      expect(error).toMatchObject({ code: 'RUN_MODEL_DESTROYED' })
      expect((await started)[0]).toBeUndefined()
      await destroyed
      await model.destroy()
      expect((await model.run(''))[0]).toMatchObject({ code: 'RUN_MODEL_DESTROYED' })
    }
  })

  it('counts retrieve scoring once per run when the table is known', async () => {
    const retrieve = defineModel({
      name: 'auto-retrieve',
      input: { kind: 'tokens', max: 8, rows: [{ kind: 'shape' }] },
      net: [{ kind: 'embed', size: 4 }],
      head: { kind: 'retrieve', size: 16 },
      budgets: definition.budgets,
    })
    const file = seededWeights(retrieve).bytes
    const table = Array.from({ length: 1857 }, (_, i) => ({ id: String(i), text: 'one' }))
    const requestAdapter = vi.fn(() => gpu.requestAdapter())
    const entry = { requestAdapter }
    expect((await availability({ definition: retrieve, gpu: entry })).backend).toBe('cpu')
    const auto = await loadModel(file, { backend: 'auto', table, gpu: entry })
    expect(auto.inspect().reason).toContain('29712')
    expect((await auto.run('one', { limit: 1 }))[0]).toBeUndefined()
    expect(auto.inspect().backend).toBe('cpu')
    expect(requestAdapter).not.toHaveBeenCalled()
    expect((await auto.run('one two', { limit: 1 }))[0]).toBeUndefined()
    expect(auto.inspect()).toMatchObject({ backend: 'webgpu', macs: plan(retrieve).macsPerToken })
    expect(auto.inspect().reason).toContain('29712')
    expect((await runLogits(auto, 'one'))[0]).toBeUndefined()
    expect(auto.inspect().backend).toBe('cpu')
    await auto.destroy()

    const missing = vi.fn(async () => null)
    const fallback = await loadModel(file, { backend: 'auto', table, gpu: { requestAdapter: missing } })
    expect((await fallback.run('one two'))[0]).toBeUndefined()
    expect(fallback.inspect().reason).toContain('no WebGPU adapter')
    expect(missing).toHaveBeenCalledOnce()
    await fallback.destroy()
  })

  it('auto picks per run by the injected threshold and gives the CPU result on both backends', async () => {
    expect(AUTO_WEBGPU_MIN_MACS).toBe(30_000)
    expect(modelPlan.macsPerToken).toBeLessThan(AUTO_WEBGPU_MIN_MACS)
    expect(modelPlan.macsPerToken * modelPlan.maxTokens).toBeGreaterThanOrEqual(AUTO_WEBGPU_MIN_MACS)
    const cpu = await loadModel(bytes, { backend: 'cpu', definition })
    const auto = await loadModel(bytes, { backend: 'auto', definition, gpu })
    expect(auto.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('not open yet') })
    const adapterThreshold = thresholdFor((await gpu.requestAdapter())?.info)
    // Before WebGPU opens, the reason names the lowest threshold.
    let threshold: typeof adapterThreshold = {
      name: 'AUTO_WEBGPU_HARDWARE_MIN_MACS',
      macs: AUTO_WEBGPU_HARDWARE_MIN_MACS,
    }
    const seen = new Set<string>()
    for (const input of randomInputs(12, 5)) {
      const count = featurize(modelPlan.definition.input, input).count
      expect(await auto.run(input)).toEqual(await cpu.run(input))
      if (modelPlan.macsPerToken * count >= AUTO_WEBGPU_HARDWARE_MIN_MACS) threshold = adapterThreshold
      expect(auto.inspect()).toMatchObject(chooseBackend(modelPlan.macsPerToken, count, threshold))
      seen.add(auto.inspect().backend)
    }
    expect([...seen].toSorted()).toEqual(['cpu', 'webgpu'])
  })

  it('auto gives overlapping short and long runs that open WebGPU the bits of a model that has it open', async () => {
    const adapter = await gpu.requestAdapter()
    if (!adapter) throw new Error('no adapter')
    const device = await adapter.requestDevice()
    const open = await loadModel(bytes, { backend: 'auto', definition, device })
    expect(open.inspect().backend).toBe('webgpu')
    const requestAdapter = vi.fn(() => gpu.requestAdapter())
    const late = await loadModel(bytes, { backend: 'auto', definition, gpu: { requestAdapter } })
    expect(requestAdapter).not.toHaveBeenCalled()
    const inputs = randomInputs(40, 41)
    const results = await Promise.all(inputs.map((input) => runLogits(late, input)))
    for (const [index, input] of inputs.entries()) expect(results[index]).toEqual(await runLogits(open, input))
    expect(requestAdapter).toHaveBeenCalledTimes(1)
    expect(await Promise.all(inputs.map((input) => late.run(input)))).toEqual(
      await Promise.all(inputs.map((input) => open.run(input))),
    )
    await late.destroy()
    await open.destroy()
    device.destroy()
  })

  it('returns RUN_GPU_FAILED from every run after the device is lost, and never throws', async () => {
    const devices: GPUDevice[] = []
    const watched = {
      async requestAdapter() {
        const adapter = await gpu.requestAdapter()
        if (!adapter) return null
        return {
          info: adapter.info,
          async requestDevice() {
            const device = await adapter.requestDevice()
            devices.push(device)
            return device
          },
        }
      },
    }
    const model: Model = await Reflect.apply(loadModel, undefined, [bytes, { backend: 'webgpu', gpu: watched }])
    const [error] = await model.run('12 kg to pounds')
    expect(error).toBeUndefined()
    for (const device of devices) device.destroy()
    await devices[0]?.lost
    for (const input of ['12 kg to pounds', '']) {
      const [lostError, data] = await model.run(input)
      expect(data).toBeUndefined()
      expect(lostError).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('was lost') })
    }
  })

  it('settles with RUN_GPU_FAILED when the device is lost while the pipelines compile', async () => {
    const adapter = await gpu.requestAdapter()
    if (!adapter) throw new Error('no adapter')
    const device = await adapter.requestDevice()
    const loading = createWebGpuBackendOn(device, modelPlan, weights)
    device.destroy()
    await device.lost
    // A compile that settles before the loss is known still opens a backend, and then its first run fails.
    const [loadError, backend] = await loading
    const [error] = loadError ? [loadError] : await backend.run(featurize(modelPlan.definition.input, 'one two'))
    expect(error).toMatchObject({ code: 'RUN_GPU_FAILED' })
  })

  it("runs on the caller's device with the CPU result, and leaves it open after destroy", async () => {
    const adapter = await gpu.requestAdapter()
    if (!adapter) throw new Error('no adapter')
    const device = await adapter.requestDevice()
    let lost = false
    const watchLoss = async () => {
      await device.lost
      lost = true
    }
    void watchLoss()
    const cpu = await loadModel(bytes, { backend: 'cpu', definition })
    const first = await loadModel(bytes, { backend: 'webgpu', definition, device })
    const second = await loadModel(bytes, { backend: 'webgpu', definition, device })
    expect(first.inspect()).toMatchObject({
      backend: 'webgpu',
      reason: `backend 'webgpu' was requested, running on the device passed as \`device\`, on ${rig?.adapter}`,
    })
    for (const input of randomInputs(10, 21)) {
      const expected = await cpu.run(input)
      expect(await first.run(input)).toEqual(expected)
      expect(await second.run(input)).toEqual(expected)
    }
    await first.destroy()
    expect(await second.run('12 kg to pounds')).toEqual(await cpu.run('12 kg to pounds'))
    await second.destroy()
    device.pushErrorScope('validation')
    device.createBuffer({ size: 16, usage: STORAGE }).destroy()
    expect(await device.popErrorScope()).toBeNull()
    expect(lost).toBe(false)
    device.destroy()
  })

  it('fails forced WebGPU startup and falls back in auto on an already-lost caller device', async () => {
    const adapter = await gpu.requestAdapter()
    if (!adapter) throw new Error('no adapter')
    const device = await adapter.requestDevice()
    device.destroy()
    await device.lost
    const threshold = thresholdFor(device.adapterInfo)
    expect(chooseBackend(modelPlan.macsPerToken, modelPlan.maxTokens, threshold).backend).toBe('webgpu')
    const forced = await loadModel(bytes, { backend: 'webgpu', definition, device })
    expect((await forced.run('12 kg to pounds'))[0]).toMatchObject({ code: 'RUN_GPU_FAILED' })
    const auto = await loadModel(bytes, { backend: 'auto', definition, device })
    expect(auto.inspect()).toMatchObject({ backend: 'cpu', reason: expect.stringContaining('WebGPU failed to start') })
  })

  it.each([
    ['internal', null],
    ['validation', 'GPUValidationError'],
  ] as const)(
    "leaves an '%s' scope the caller opens on the shared device to the caller while the model loads and runs",
    async (filter, caught) => {
      const adapter = await gpu.requestAdapter()
      if (!adapter) throw new Error('no adapter')
      const device = await adapter.requestDevice()
      // The caller opens a scope, starts the model, and makes an invalid call before the model settles. A model that
      // kept a scope of its own open across an await would swap scopes with the caller: an 'internal' scope would get
      // the model's validation error, a 'validation' scope would lose the caller's own error to the model.
      const invalid = () => device.createBuffer({ size: 16, usage: MAP_READ | STORAGE })
      device.pushErrorScope(filter)
      const loading = loadModel(bytes, { backend: 'webgpu', definition, device })
      invalid()
      expect(nameOf(await device.popErrorScope())).toBe(caught)
      const model = await loading
      expect(model.inspect().backend).toBe('webgpu')
      device.pushErrorScope(filter)
      const running = model.run('12 kg to pounds')
      invalid()
      expect(nameOf(await device.popErrorScope())).toBe(caught)
      expect((await running)[0]).toBeUndefined()
      expect(await model.run('12 kg to pounds')).toEqual(
        await (await loadModel(bytes, { backend: 'cpu', definition })).run('12 kg to pounds'),
      )
      await model.destroy()
      device.destroy()
    },
  )

  it('returns RUN_GPU_FAILED when a pass fails WGSL validation at load', async () => {
    const broken: ForwardOp<DenseLayer> = {
      ...forwardOps.dense,
      wgsl: (op, io) =>
        forwardOps.dense.wgsl(op, io).map((pass) => ({ ...pass, code: pass.code.replace('fn main', 'fn mian') })),
    }
    const ops = { layers: { ...forwardOps, dense: broken }, heads: headForwardOps }
    const [error, backend] = await createWebGpuBackend(gpu, modelPlan, weights, ops)
    expect(backend).toBeUndefined()
    expect(error).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('dense') })
  })

  it('returns RUN_GPU_FAILED when a run fails validation', async () => {
    const tooWide: ForwardOp<DenseLayer> = {
      ...forwardOps.dense,
      wgsl: (op, io) =>
        forwardOps.dense.wgsl(op, io).map((pass) => ({ ...pass, dispatch: () => [1 << 20, 1, 1] as const })),
    }
    const ops = { layers: { ...forwardOps, dense: tooWide }, heads: headForwardOps }
    const [loadError, backend] = await createWebGpuBackend(gpu, modelPlan, weights, ops)
    expect(loadError).toBeUndefined()
    const rows = featurize(modelPlan.definition.input, 'one two')
    const [error, data] = (await backend?.run(rows)) ?? []
    expect(data).toBeUndefined()
    expect(error).toMatchObject({ code: 'RUN_GPU_FAILED', message: expect.stringContaining('validation') })
  })
})
