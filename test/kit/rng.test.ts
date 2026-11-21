import { describe, expect, it } from 'vite-plus/test'
import { createRandom } from '../../src/kit/rng.ts'

const take = (seed: number, count: number) => {
  const random = createRandom(seed)
  return Array.from({ length: count }, () => random())
}

describe('createRandom', () => {
  it('gives fixed values for fixed seeds, so datasets and initial weights never drift', () => {
    expect(take(1, 3)).toEqual([0.6270739405881613, 0.002735721180215478, 0.5274470399599522])
    expect(take(42, 3)).toEqual([0.6011037519201636, 0.44829055899754167, 0.8524657934904099])
  })

  it('gives the same sequence for the same seed and a different one for another seed', () => {
    expect(take(7, 1_000)).toEqual(take(7, 1_000))
    expect(take(7, 20)).not.toEqual(take(8, 20))
  })

  it('reads the seed as an unsigned 32-bit integer', () => {
    expect(take(2 ** 32 + 5, 10)).toEqual(take(5, 10))
    expect(take(-1, 10)).toEqual(take(0xffffffff, 10))
  })

  it('stays in [0, 1) and spreads evenly', () => {
    const values = take(3, 20_000)
    expect(values.every((value) => value >= 0 && value < 1)).toBe(true)
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length
    expect(mean).toBeCloseTo(0.5, 1)
    const tenths = Array.from({ length: 10 }, (_, d) => values.filter((v) => Math.floor(v * 10) === d).length)
    expect(Math.min(...tenths)).toBeGreaterThan(1_800)
  })
})
