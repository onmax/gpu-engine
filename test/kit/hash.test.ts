import { describe, expect, it } from 'vite-plus/test'
import { FNV_BASIS, fnv1aBytes, fnvBasis, hashBytes } from '../../src/kit/hash.ts'

const utf8 = (text: string) => new TextEncoder().encode(text)

describe('fnv1aBytes', () => {
  it('matches the published FNV-1a 32-bit test vectors', () => {
    expect(fnv1aBytes(new Uint8Array(), FNV_BASIS)).toBe(0x811c9dc5)
    expect(fnv1aBytes(new Uint8Array([0x61]), FNV_BASIS)).toBe(0xe40c292c)
    expect(fnv1aBytes(new Uint8Array([0x66, 0x6f, 0x6f, 0x62, 0x61, 0x72]), FNV_BASIS)).toBe(0xbf9cf968)
  })

  it('returns an unsigned 32-bit integer', () => {
    for (const bytes of [utf8('x'), utf8('kilogram'), new Uint8Array([0xff, 0x00, 0x80])]) {
      const hash = fnv1aBytes(bytes, fnvBasis(3))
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
