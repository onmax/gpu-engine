import { describe, expect, it } from 'vite-plus/test'
import { FNV_BASIS, fnv1a, fnv1aBytes, fnvBasis, hashBytes } from '../../src/kit/hash.ts'

// Invisible code points, spelled out so no editor or formatter can normalise them away.
const EMOJI_STYLE = String.fromCodePoint(0xfe0f)

const utf8 = (text: string) => new TextEncoder().encode(text)

describe('fnv1a', () => {
  it('matches the published FNV-1a 32-bit test vectors', () => {
    expect(fnv1a('', FNV_BASIS)).toBe(0x811c9dc5)
    expect(fnv1a('a', FNV_BASIS)).toBe(0xe40c292c)
    expect(fnv1a('foobar', FNV_BASIS)).toBe(0xbf9cf968)
  })

  it('hashes the UTF-8 bytes of the text', () => {
    expect(fnv1a('é', FNV_BASIS)).toBe(fnv1aBytes(new Uint8Array([0xc3, 0xa9]), FNV_BASIS))
    expect(fnv1a('東京', 12_345)).toBe(fnv1aBytes(utf8('東京'), 12_345))
  })

  it('returns an unsigned 32-bit integer', () => {
    for (const word of ['x', 'kilogram', `❤${EMOJI_STYLE}`, 'ÉCOLE']) {
      const hash = fnv1a(word, fnvBasis(3))
      expect(Number.isInteger(hash) && hash >= 0 && hash < 2 ** 32).toBe(true)
    }
  })
})

describe('fnvBasis', () => {
  it('starts at the standard offset basis and steps by 0x9e3779b9 modulo 2^32', () => {
    expect(fnvBasis(0)).toBe(0x811c9dc5)
    expect(fnvBasis(1)).toBe(0x1f54177e)
    expect(fnvBasis(2)).toBe((0x811c9dc5 + 2 * 0x9e3779b9) % 2 ** 32)
  })
})

describe('hashBytes', () => {
  it('writes two lanes as 16 lowercase hex characters, lane 0 first', () => {
    expect(hashBytes(new Uint8Array())).toBe('811c9dc51f54177e')
    expect(hashBytes(utf8('{"name":"x"}'))).toBe('74631a7cda072007')
    const bytes = utf8('any definition')
    const lane = (n: number) => fnv1aBytes(bytes, fnvBasis(n)).toString(16).padStart(8, '0')
    expect(hashBytes(bytes)).toBe(lane(0) + lane(1))
  })

  it('changes when one byte changes', () => {
    expect(hashBytes(utf8('{"max":64}'))).not.toBe(hashBytes(utf8('{"max":65}')))
  })
})
