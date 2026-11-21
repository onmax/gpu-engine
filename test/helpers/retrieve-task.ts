// A synthetic retrieve task: a table of 20 rows of three made-up words each, and queries that are noisy copies of one
// row (words shuffled, one sometimes dropped, one sometimes misspelt, a filler word sometimes added). Gold is the id
// of the row the query copies.

import { defineModel } from '../../src/define.ts'
import type { Example, Random, TableRow } from '../../src/types.ts'
import { testRandom } from './gradcheck.ts'

const syllables = ['ba', 'ko', 'mi', 'tu', 're', 'sa', 'lo', 'pe', 'ni', 'vu', 'da', 'ge']

/** A made-up word, distinct from every word in `used`. */
function word(random: Random, used: Set<string>): string {
  for (;;) {
    const pick = () => syllables[Math.floor(random() * syllables.length)] ?? ''
    const candidate = pick() + pick() + pick()
    if (!used.has(candidate)) {
      used.add(candidate)
      return candidate
    }
  }
}

export interface RetrieveTask {
  readonly table: readonly TableRow[]
  /** `count` queries, each a noisy copy of a random row, with fillers from the set's own list. */
  queries(count: number, seed: number, fillers: readonly string[]): Example[]
}

export function retrieveTask(rows = 20, seed = 7): RetrieveTask {
  const random = testRandom(seed)
  const used = new Set<string>()
  const words = Array.from({ length: rows }, () => [word(random, used), word(random, used), word(random, used)])
  const table = words.map((list, index) => ({ id: `row-${index}`, text: list.join(' ') }))
  return {
    table,
    queries(count, querySeed, fillers) {
      const draw = testRandom(querySeed)
      const pick = <T>(list: readonly T[]): T => {
        const item = list[Math.floor(draw() * list.length)]
        if (item === undefined) throw new Error('empty list')
        return item
      }
      return Array.from({ length: count }, () => {
        const row = Math.floor(draw() * rows)
        const tokens = [...(words[row] ?? [])]
        if (draw() < 0.5) tokens.splice(Math.floor(draw() * tokens.length), 1)
        if (draw() < 0.3) {
          const at = Math.floor(draw() * tokens.length)
          const original = tokens[at] ?? ''
          const cut = 1 + Math.floor(draw() * (original.length - 1))
          tokens[at] = original.slice(0, cut) + pick(['x', 'q', 'z']) + original.slice(cut + 1)
        }
        for (let k = tokens.length - 1; k > 0; k--) {
          const j = Math.floor(draw() * (k + 1))
          const value = tokens[k] ?? ''
          tokens[k] = tokens[j] ?? ''
          tokens[j] = value
        }
        if (draw() < 0.7) tokens.splice(Math.floor(draw() * (tokens.length + 1)), 0, pick(fillers))
        return { input: tokens.join(' '), gold: [`row-${row}`] }
      })
    },
  }
}

export const retrieveModel = defineModel({
  name: 'synthetic-retrieve',
  input: { kind: 'tokens', max: 8, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 256, k: 2 }] },
  net: [
    { kind: 'embed', size: 16 },
    { kind: 'dense', size: 16, activation: 'tanh' },
  ],
  head: { kind: 'retrieve', size: 16 },
  quant: { kind: 'int6', qatFrom: 0.7 },
  budgets: { brotliBytes: 20_000, macsPerToken: 5_000 },
})
