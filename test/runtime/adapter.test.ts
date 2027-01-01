import { describe, expect, it } from 'vite-plus/test'
import { softwareAdapter } from '../../src/harness/adapter.ts'
import { infoName, thresholdFor } from '../../src/runtime/adapter.ts'
import { AUTO_WEBGPU_HARDWARE_MIN_MACS, AUTO_WEBGPU_MIN_MACS } from '../../src/runtime/auto.ts'

const software = { name: 'AUTO_WEBGPU_MIN_MACS', macs: AUTO_WEBGPU_MIN_MACS }
const hardware = { name: 'AUTO_WEBGPU_HARDWARE_MIN_MACS', macs: AUTO_WEBGPU_HARDWARE_MIN_MACS }

describe('thresholdFor', () => {
  it.each([
    ['a named adapter that says it is no fallback', { vendor: 'apple', isFallbackAdapter: false }],
    ['a named adapter without isFallbackAdapter', { vendor: 'apple', architecture: 'metal-3' }],
    ['an adapter with only a description', { vendor: '', architecture: '', description: 'Some GPU' }],
  ])('takes the hardware threshold for %s', (_name, info) => {
    expect(thresholdFor(info)).toEqual(hardware)
  })

  it.each([
    ['a fallback adapter, whatever its name', { vendor: 'apple', isFallbackAdapter: true }],
    ['llvmpipe', { vendor: 'mesa', architecture: 'software', description: 'llvmpipe (LLVM 20)' }],
    ['SwiftShader', { vendor: 'google', architecture: 'swiftshader', isFallbackAdapter: false }],
    ['WARP', { vendor: 'microsoft', architecture: 'warp' }],
    ['an adapter with empty names', { vendor: '', architecture: '', description: '', isFallbackAdapter: false }],
    ['an adapter with empty info', {}],
    ['an adapter without info', undefined],
    ['an adapter with null info', null],
  ])('takes the software threshold for %s', (_name, info) => {
    expect(thresholdFor(info)).toEqual(software)
  })
})

describe('adapter names', () => {
  it('names the software rasterizer, and nothing for a hardware or unnamed adapter', () => {
    expect(softwareAdapter('mesa software llvmpipe')).toBe('software adapter (llvmpipe)')
    expect(softwareAdapter('acme software')).toBe('software adapter')
    expect(softwareAdapter('apple metal-3')).toBeUndefined()
    expect(softwareAdapter(infoName(undefined))).toBeUndefined()
  })
})
