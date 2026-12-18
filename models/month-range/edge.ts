// Hand-written edge and adversarial cases: shorthand signs, fiscal years, compound numbers, typos, invalid numeric
// dates, and common English words that spelling repair must leave alone. `node edge.ts` writes data/dev/edge.jsonl,
// and generate.ts skips these inputs so no generated set holds them.
import { mkdirSync, writeFileSync } from 'node:fs'
import { tokenize } from 'gpu-engine'
import { correct } from './src/spell.ts'

export const edge: readonly (readonly [input: string, tags: string])[] = [
  ['2026-12', 'year other month'],
  ['2026-01', 'year other month'],
  ['2026-27', 'year sep year'],
  ['2025-26', 'year sep year'],
  ['01/2026 - 06/2026', 'month other year sep month other year'],
  ['2026-01 to 2026-06', 'year other month sep year other month'],
  ['1/26 - 6/26', 'month other year sep month other year'],
  ['Q1-Q3 2026', 'quarter quarter sep quarter quarter year'],
  ['2026 Q1-Q3', 'year quarter quarter sep quarter quarter'],
  ['H1-H2 2026', 'half half sep half half year'],
  ['FY26', 'other year'],
  ['FY2026', 'other year'],
  ['FY 27', 'other year'],
  ["jan '26", 'month other year'],
  ["jan '26 - jun '26", 'month other year sep month other year'],
  ['between mar and aug 2026', 'other month sep month year'],
  ['-6m', 'past count unit'],
  ['+6m', 'future count unit'],
  ['-12 months', 'past count unit'],
  ['+18 months', 'future count unit'],
  ['last twenty-four months', 'past count other count unit'],
  ['last thirty-six months', 'past count other count unit'],
  ['last fifteen months', 'past count unit'],
  ['last forty eight months', 'past count count unit'],
  ['rolling 12 months', 'past count unit'],
  ['6 months forward', 'count unit future'],
  ['6 months ahead', 'count unit future'],
  ['6 months ago', 'count unit past'],
  ['last year to next year', 'past unit sep future unit'],
  ['this year to next year', 'this unit sep future unit'],
  ['since last year', 'since past unit'],
  ['until next year', 'until future unit'],
  ['all 6 months', 'other count unit'],
  ['all of 2026', 'other other year'],
  ['all of Q3 2026', 'other other quarter quarter year'],
  ['esptember 2026', 'month year'],
  ['febuary 2026', 'month year'],
  ['decemebr 2026', 'month year'],
  ['last 2 quarterx', 'past count unit'],
  ['last 6 monthx', 'past count unit'],
  ['upcomng 6 months', 'future count unit'],
  ['prevous year', 'past unit'],
  ['past 0 months', 'past count unit'],
  ['13/2026', 'month other year'],
  ['00/2026', 'other other year'],
  ['2 bears', 'other other'],
  ['orange', 'other'],
  ['pending 2026', 'other year'],
  ['sku 42', 'other other'],
  ['order 12', 'other other'],
]

if (import.meta.main) {
  const rows = edge.map(([typed, tags]) => {
    const input = correct(typed)
    const gold = tags.split(' ')
    if (tokenize(input).length !== gold.length) throw new Error(`"${input}" has ${tokenize(input).length} tokens`)
    return JSON.stringify({ input, gold, group: 'dev-edge' })
  })
  mkdirSync('data/dev', { recursive: true })
  writeFileSync('data/dev/edge.jsonl', `${rows.join('\n')}\n`)
  console.log(`wrote ${rows.length} rows to data/dev/edge.jsonl`)
}
