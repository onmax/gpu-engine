// `compareParity` destroys both models it loads, on a pass and on a failure (SPEC.md section 10), and its adapter
// install fix is written for npm. `loadModel` is wrapped so the WebGPU side runs on the CPU: no adapter is needed.

import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { compareParity, edgeFixtures, openWebGpu, type WebGpuEntry } from '../../src/harness/parity.ts'
import { loadProject } from '../../src/harness/project.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'

const { destroyed, failGpu } = vi.hoisted(() => ({ destroyed: [] as string[], failGpu: { value: false } }))

vi.mock('../../src/runtime/load.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/runtime/load.ts')>()
  const loadModel: typeof actual.loadModel = async (weights, options) => {
    const side = options.backend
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
// The wrapped loadModel never asks this entry point for an adapter.
const gpu: GPU = Reflect.apply(Object, undefined, [{ requestAdapter: () => Promise.resolve(null) }])
const webgpu: WebGpuEntry = { gpu, adapter: 'test' }
const temps: string[] = []

afterEach(() => {
  destroyed.length = 0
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
