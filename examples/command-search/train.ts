// Train and dev queries for the command search model: noisy copies of a table row (some of its words, shuffled, with a
// filler word). Gold is the id of the copied row. `pnpm examples` calls `rows` with a seeded random source for each
// split and trains with `options` against `table`.
import { readFileSync } from 'node:fs'
import { tokenize } from 'gpu-engine'
import type { Example, Random, TableRow, TrainOptions } from 'gpu-engine'

export const title = 'Command search'

export const options: TrainOptions = {
  seeds: [1],
  epochs: 20,
  batch: 8,
  learningRate: 0.02,
  warmup: 0.1,
  budgetSeconds: 120,
  negatives: 8,
}

export const table: TableRow[] = readFileSync(new URL('table.jsonl', import.meta.url), 'utf8')
  .split('\n')
  .filter((line) => line.trim() !== '')
  .map((line) => JSON.parse(line))

// Common words a query wraps around the command words. Made-up words stand in for any other word the model never saw.
const fillers = [
  'please',
  'the',
  'a',
  'an',
  'how',
  'do',
  'i',
  'can',
  'you',
  'my',
  'me',
  'now',
  'this',
  'that',
  'to',
  'for',
  'of',
  'in',
  'on',
  'it',
  'is',
  'want',
  'make',
  'turn',
  'set',
  'get',
  'use',
  'all',
  'some',
  'with',
  'and',
  'where',
]
const syllables = ['ba', 'ko', 'mi', 'tu', 're', 'sa', 'lo', 'pe', 'ni', 'vu', 'da', 'ge']

function filler(random: Random): string {
  if (random() < 0.7) return pick(random, fillers)
  return Array.from({ length: 2 + Math.floor(random() * 2) }, () => pick(random, syllables)).join('')
}

function pick<T>(random: Random, list: readonly T[]): T {
  const item = list[Math.floor(random() * list.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

function query(random: Random): Example {
  const row = pick(random, table)
  const words = tokenize(row.text).map((token) => token.text)
  const kept = words.filter(() => random() < 0.6)
  if (kept.length === 0) kept.push(pick(random, words))
  for (let k = kept.length - 1; k > 0; k--) {
    const j = Math.floor(random() * (k + 1))
    const value = kept[k] ?? ''
    kept[k] = kept[j] ?? ''
    kept[j] = value
  }
  const extra = Math.floor(random() * 4)
  for (let k = 0; k < extra; k++) kept.splice(Math.floor(random() * (kept.length + 1)), 0, filler(random))
  return { input: kept.join(' '), gold: [row.id] }
}

/** The queries of one split. */
export function rows(split: 'train' | 'dev', random: Random): Example[] {
  return Array.from({ length: split === 'train' ? 1500 : 200 }, () => query(random))
}
