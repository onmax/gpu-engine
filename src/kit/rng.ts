// Seeded random numbers (mulberry32). Owner: K1.

import type { Random } from '../types.ts'

/** A seeded source of uniform numbers in [0, 1). The same seed gives the same sequence everywhere. */
export function createRandom(_seed: number): Random {
  throw new Error('not implemented: K1')
}
