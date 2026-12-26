import { describe, expect, it, vi } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { seededWeights, wideModel } from './model.ts'

vi.mock('../../src/runtime/webgpu.ts', () => {
  throw new Error('the chunk is gone')
})

const { bytes } = seededWeights(wideModel)
const gpu = { requestAdapter: () => Promise.resolve({ info: { vendor: 'apple' } }) }

describe('a WebGPU chunk that does not load', () => {
  it('auto runs on the CPU and says why', async () => {
    const model = await loadModel(bytes, { backend: 'auto', gpu })
    const [longError, longTags] = await model.run('one '.repeat(1024))
    expect(longError).toBeUndefined()
    expect(longTags).toHaveLength(1024)
    expect(model.inspect()).toMatchObject({
      backend: 'cpu',
      reason: expect.stringMatching(/"WebGPU failed to start": RUN_GPU_FAILED: .*the WebGPU code did not load/),
    })
    const [error, tags] = await model.run('one two')
    expect(error).toBeUndefined()
    expect(tags).toHaveLength(2)
  })

  it('is not needed on a software adapter whose threshold no run can reach', async () => {
    const { bytes: shorter } = seededWeights({ ...wideModel, input: { ...wideModel.input, max: 256 } })
    const software = { requestAdapter: () => Promise.resolve({ info: { architecture: 'swiftshader' } }) }
    const model = await loadModel(shorter, { backend: 'auto', gpu: software })
    expect((await model.run('one '.repeat(256)))[0]).toBeUndefined()
    expect(model.inspect()).toMatchObject({
      backend: 'cpu',
      reason: expect.stringMatching(/"below the WebGPU threshold": .* at input\.max, .*, on swiftshader$/),
    })
  })

  it('webgpu reports RUN_GPU_FAILED', async () => {
    const model = await loadModel(bytes, { backend: 'webgpu', gpu })
    const [error] = await model.run('one two')
    expect(error?.code).toBe('RUN_GPU_FAILED')
    expect(error?.message).toContain('the WebGPU code did not load')
  })
})
