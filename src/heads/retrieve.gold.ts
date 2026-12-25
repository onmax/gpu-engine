// Gold of a `retrieve` head, for the trainer and the evaluation. It lives apart from `retrieve.ts`, which every shipped
// model carries for WebGPU, so a shipped model holds no gold check.

import { evalError } from '../runtime-errors.ts'
import type { Gold, RetrieveMatch } from '../types.ts'
import { tableIds } from './cpu.ts'

/**
 * The positions of a retrieve gold in `ids`: an array of at least one id, no repeats, else `DATA_ROW_INVALID`; an id
 * that names no row is `DATA_LABEL_UNKNOWN`. Messages give counts, never ids.
 */
export function goldRows(gold: Gold, ids: readonly string[]): number[] {
  if (typeof gold === 'string' || gold.length === 0) {
    throw evalError('DATA_ROW_INVALID', 'a retrieve head needs `gold` as an array of at least one table row id')
  }
  const values: readonly unknown[] = gold
  const positions: number[] = []
  for (const [index, id] of values.entries()) {
    if (typeof id !== 'string') throw evalError('DATA_ROW_INVALID', `gold[${index}] is not a table row id`)
    const position = ids.indexOf(id)
    if (position < 0) {
      throw evalError('DATA_LABEL_UNKNOWN', `gold[${index}] names none of the ${ids.length} table rows`)
    }
    if (positions.includes(position)) throw evalError('DATA_ROW_INVALID', `gold[${index}] repeats an earlier id`)
    positions.push(position)
  }
  return positions
}

/**
 * Gold in the shape of the head's output, the ranking a perfect model gives: the gold rows in gold order with score 1,
 * then every other row in table order with score 0. Scores compare it with the model's ranking (SPEC.md section 6).
 */
export function goldRanking(gold: Gold, ids: readonly string[]): RetrieveMatch[] {
  const positions = goldRows(gold, tableIds(ids))
  const ranking = positions.map((position) => ({ id: ids[position] ?? '', score: 1 }))
  const isGold = new Uint8Array(ids.length)
  for (const position of positions) isGold[position] = 1
  for (const [index, id] of ids.entries()) if (isGold[index] === 0) ranking.push({ id, score: 0 })
  return ranking
}
