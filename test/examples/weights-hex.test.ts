// Every template, example and shipped model decodes its inline hex weights itself, in `load()`. These tests replace
// `src/weights.ts` and read the bytes `load()` hands to `loadModel`.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

const repo = join(import.meta.dirname, '../..')
const heads = ['tag', 'pooled', 'retrieve'] as const
const generated = heads.flatMap((head) => [`templates/${head}`, `examples/${head}`])
const promoted = [...heads.map((head) => `examples/${head}`), 'models/month-range']

/** The bytes `load()` of the package in `dir` passes to `loadModel` when its `weightsHex` is `hex`. */
async function decoded(dir: string, hex?: string): Promise<Uint8Array> {
  const loadModel = vi.fn<(bytes: Uint8Array) => Promise<object>>(async () => ({}))
  vi.resetModules()
  vi.doMock('gpu-engine', () => ({ loadModel }))
  if (hex !== undefined) vi.doMock(join(repo, dir, 'src/weights.ts'), () => ({ weightsHex: hex }))
  const entry: { load(options: { backend: 'cpu' }): Promise<unknown> } = await import(join(repo, dir, 'src/index.ts'))
  await entry.load({ backend: 'cpu' })
  vi.doUnmock(join(repo, dir, 'src/weights.ts'))
  const bytes = loadModel.mock.calls[0]?.[0]
  if (bytes === undefined) throw new Error(`${dir}: load() did not call loadModel`)
  return bytes
}

/** What `parseInt` reads from each pair of characters: 0 when the first one is not a hex digit. */
function parsed(hex: string): Uint8Array {
  return Uint8Array.from({ length: Math.floor(hex.length / 2) }, (_, index) =>
    Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16),
  )
}

afterEach(() => {
  vi.doUnmock('gpu-engine')
  vi.resetModules()
})

describe('the inline hex weights', () => {
  it.each(promoted)('%s: decode to the bytes of its promoted weights file', async (dir) => {
    const [file, ...others] = readdirSync(join(repo, dir, 'weights')).filter((name) => name.endsWith('.bin'))
    expect(others).toEqual([])
    const bytes = await decoded(dir)
    expect(Buffer.compare(bytes, readFileSync(join(repo, dir, 'weights', file ?? '')))).toBe(0)
  })

  it.each([...generated, 'models/month-range'])('%s: decode all 256 bytes, in either case, and none', async (dir) => {
    const all = Uint8Array.from({ length: 256 }, (_, value) => value)
    const hex = Buffer.from(all).toString('hex')
    expect(await decoded(dir, hex)).toEqual(all)
    expect(await decoded(dir, hex.toUpperCase())).toEqual(all)
    expect(await decoded(dir, '')).toEqual(new Uint8Array(0))
  })

  it.each(generated)('%s: drop a half byte, and read damaged hex as parseInt does', async (dir) => {
    expect(await decoded(dir, '4')).toEqual(new Uint8Array(0))
    expect(await decoded(dir, '47504')).toEqual(Uint8Array.of(0x47, 0x50))
    // Every char code around the hex digits, and some past ASCII, as the first and as the second digit of a byte.
    const codes = [...Array.from({ length: 128 }, (_, code) => code), 0xe9, 0x0130, 0x0141, 0xff11, 0xd83d]
    const damaged = codes.map((code) => `${String.fromCharCode(code)}7a${String.fromCharCode(code)}`).join('')
    expect(await decoded(dir, damaged)).toEqual(parsed(damaged))
  })
})
