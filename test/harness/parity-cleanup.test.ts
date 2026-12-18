// `compareParity` destroys both models it loads, on a pass and on a failure (SPEC.md section 10), names the adapter it
// hands the WebGPU side, and its adapter install fix is written for npm. `loadModel` is wrapped so the WebGPU side
// runs on the CPU: the adapters are plain objects.

import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { compareParity, edgeFixtures, openWebGpu, type WebGpuEntry } from '../../src/harness/parity.ts'
import { loadProject } from '../../src/harness/project.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'

const { destroyed, failGpu, handed } = vi.hoisted(() => ({
  destroyed: [] as string[],
  failGpu: { value: false },
  // What the WebGPU side's entry point answers to two `requestAdapter` calls, per loaded model.
  handed: [] as [object | null, object | null][],
}))

vi.mock('../../src/runtime/load.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/runtime/load.ts')>()
  const loadModel: typeof actual.loadModel = async (weights, options) => {
    const side = options.backend
    if (side === 'webgpu' && options.gpu !== undefined) {
      handed.push([await options.gpu.requestAdapter(), await options.gpu.requestAdapter()])
    }
    // The WebGPU side runs on the CPU, or fails to load when a test asks for a failure.
    const model = await actual.loadModel(failGpu.value && side === 'webgpu' ? new Uint8Array(0) : weights, {
      ...options,
      backend: 'cpu',
    })
    const destroy = model.destroy.bind(model)
    model.destroy = async () => {
      destroyed.push(side)
      await destroy()
    }
    return model
  }
  return { ...actual, loadModel }
})

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
/** A synthetic entry point: each `requestAdapter` call answers the next of `answers`, a fresh object each time. */
function entryOf(answers: readonly (string | null | Error)[]): { gpu: GPU; adapters: object[] } {
  const adapters: object[] = []
  let calls = 0
  const requestAdapter = async () => {
    const answer = answers[calls++ % answers.length]
    if (answer instanceof Error) throw answer
    if (answer === null || answer === undefined) return null
    const adapter = { info: { vendor: answer, architecture: '', description: '' } }
    adapters.push(adapter)
    return adapter
  }
  return { gpu: Reflect.apply(Object, undefined, [{ requestAdapter }]), adapters }
}

const webgpu: WebGpuEntry = { gpu: entryOf(['test']).gpu, adapter: 'test' }
const temps: string[] = []

afterEach(() => {
  destroyed.length = 0
  handed.length = 0
  failGpu.value = false
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

async function subject() {
  const project = await loadProject(fixture)
  const modelPlan = plan(project.model)
  const bytes = encode(toWeightsFile(modelPlan, new Float32Array(modelPlan.size).fill(0.01)))
  return { project, bytes, fixtures: edgeFixtures(project.model.input.max) }
}

describe('compareParity', () => {
  it('destroys the CPU and the WebGPU model after a pass', async () => {
    const { project, bytes, fixtures } = await subject()
    const result = await compareParity(project, bytes, fixtures, webgpu)
    expect(result.diagnostics).toEqual([])
    expect(destroyed.toSorted()).toEqual(['cpu', 'webgpu'])
  })

  it('destroys both models when a run fails and the comparison throws', async () => {
    const { project, bytes, fixtures } = await subject()
    failGpu.value = true
    await expect(compareParity(project, bytes, fixtures, webgpu)).rejects.toThrow(/the WebGPU runtime on edge/)
    expect(destroyed.toSorted()).toEqual(['cpu', 'webgpu'])
  })
})

describe('PARITY_ADAPTER_MISSING', () => {
  it('names the npm install, the package manager a scaffolded package uses', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-parity-npm-'))
    temps.push(dir)
    const error = await openWebGpu(dir).then(
      () => undefined,
      (caught: unknown) => caught,
    )
    expect(error).toBeInstanceOf(GpuEngineError)
    const { diagnostic } = error instanceof GpuEngineError ? error : { diagnostic: undefined }
    expect(diagnostic?.code).toBe('PARITY_ADAPTER_MISSING')
    expect(diagnostic?.message).toContain('npm install --save-dev webgpu@^0.6.2')
    expect(diagnostic?.fix).toContain('npm install --save-dev webgpu@^0.6.2')
    expect(`${diagnostic?.message} ${diagnostic?.fix}`).not.toContain('pnpm')
  })
})

describe('the adapter a comparison names', () => {
  it('is the adapter the WebGPU side ran on, even when the entry point alternates adapters', async () => {
    const { project, bytes, fixtures } = await subject()
    // openWebGpu's request found the hardware adapter; the next request finds the software one.
    const alternating = entryOf(['Example Vendor GPU 9000', 'llvmpipe'])
    const opened = { gpu: alternating.gpu, adapter: 'Example Vendor GPU 9000' }
    await alternating.gpu.requestAdapter()
    const result = await compareParity(project, bytes, fixtures, opened)
    expect(result.diagnostics).toEqual([])
    expect(result.adapter).toBe('llvmpipe')
    expect(handed).toHaveLength(1)
    expect(handed[0]?.[0]).toBe(alternating.adapters[1])
  })

  it('requests a fresh adapter for each comparison and hands each one out once', async () => {
    const { project, bytes, fixtures } = await subject()
    const alternating = entryOf(['Example Vendor GPU 9000', 'llvmpipe'])
    const opened = { gpu: alternating.gpu, adapter: 'Example Vendor GPU 9000' }
    const first = await compareParity(project, bytes, fixtures, opened)
    const second = await compareParity(project, bytes, fixtures, opened)
    expect([first.adapter, second.adapter]).toEqual(['Example Vendor GPU 9000', 'llvmpipe'])
    expect(alternating.adapters).toHaveLength(2)
    expect(alternating.adapters[0]).not.toBe(alternating.adapters[1])
    expect(handed).toEqual([
      [alternating.adapters[0], null],
      [alternating.adapters[1], null],
    ])
  })

  it('is PARITY_ADAPTER_MISSING with the install fix when the request finds no adapter or throws', async () => {
    const { project, bytes, fixtures } = await subject()
    for (const answer of [null, new Error('device enumeration failed')]) {
      const entry = { gpu: entryOf([answer]).gpu, adapter: 'Example Vendor GPU 9000' }
      const error = await compareParity(project, bytes, fixtures, entry).then(
        () => undefined,
        (caught: unknown) => caught,
      )
      expect(error).toBeInstanceOf(GpuEngineError)
      const { diagnostic } = error instanceof GpuEngineError ? error : { diagnostic: undefined }
      expect(diagnostic?.code).toBe('PARITY_ADAPTER_MISSING')
      expect(diagnostic?.fix).toContain('mesa-vulkan-drivers')
    }
    expect(destroyed).toEqual([])
  })
})
