// A package built from another head has no retrieve code: `gpu-engine build` puts a function that throws in place of
// every export of that code (SPEC.md section 6, Build).
import { describe, expect, it, vi } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { retrieveModel } from '../helpers/retrieve-task.ts'
import { seededWeights } from './model.ts'

const leftOut = vi.hoisted(
  () => (names: readonly string[]) =>
    Object.fromEntries(
      names.map((name) => [
        name,
        () => {
          throw new Error('RUN_HEAD_MISSING')
        },
      ]),
    ),
)
vi.mock('../../src/heads/retrieve.cpu.ts', async (original) => leftOut(Object.keys(await original())))
vi.mock('../../src/runtime/shared-rows.ts', async (original) => leftOut(Object.keys(await original())))
vi.mock('../../src/runtime/table.ts', async (original) => leftOut(Object.keys(await original())))

describe('retrieve weights in a package built from another head', () => {
  const { bytes } = seededWeights(retrieveModel, 1)
  const table = [{ id: 'open', text: 'open a file' }]

  it.each([
    ['cpu', { table }],
    ['auto', { table }],
    ['webgpu', { table }],
    ['cpu', {}],
  ] as const)('fails on %s with %o, and says how to build a package that runs them', async (backend, rest) => {
    const model = await loadModel(bytes, { backend, ...rest })
    const [error] = await model.run('open a file')
    expect(error?.code).toBe('RUN_HEAD_MISSING')
    expect(error?.message).toContain('built without the code for a retrieve head')
    expect(error?.fix).toContain('Build the package from a retrieve model')
    expect(model.inspect().reason).toContain('RUN_HEAD_MISSING')
  })
})

// vite.config.ts packs these modules as `dist/retrieve.mjs`.
describe('the code a build leaves out', () => {
  it.each([
    '../../src/heads/retrieve.cpu.ts',
    '../../src/heads/retrieve.wgsl.ts',
    '../../src/runtime/shared-rows.ts',
    '../../src/runtime/table.ts',
  ])('%s exports functions only, since a function takes the place of each export', async (file) => {
    const exported = Object.entries(await vi.importActual<Record<string, unknown>>(file))
    expect(exported.length).toBeGreaterThan(0)
    expect(exported.filter(([, value]) => typeof value !== 'function').map(([name]) => name)).toEqual([])
  })
})
