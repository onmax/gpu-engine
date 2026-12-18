// Phrases written by hand, one tag per token: the examples the model was asked for, plus a few more of the same
// kind. `node brief.ts` writes them as the dev set `brief`, each after the spelling repair the model runs behind. The generators in generate.ts skip these inputs, so no
// generated set holds one of them.
import { mkdirSync, writeFileSync } from 'node:fs'
import { tokenize } from 'gpu-engine'
import { correct } from './src/spell.ts'

export const brief: readonly (readonly [input: string, tags: string])[] = [
  ['last 6 months', 'past count unit'],
  ['next 12 months', 'future count unit'],
  ['last 12 and next 12 months', 'past count other future count unit'],
  ['past year', 'past unit'],
  ['Q3 2026', 'quarter quarter year'],
  ['q1 27', 'quarter quarter year'],
  ['H2 2026', 'half half year'],
  ['2026', 'year'],
  ['2026-2027', 'year sep year'],
  ['Mar–Aug 2026', 'month sep month year'],
  ['mar to jun 2026', 'month sep month year'],
  ['oct 2025 to october 2026', 'month year sep month year'],
  ['since mar 2025', 'since month year'],
  ['until summer 2027', 'until season year'],
  ['may 26', 'month year'],
  ['12/2026', 'month other year'],
  ['ytd', 'ytd'],
  ['this year', 'this unit'],
  ['next year', 'future unit'],
  ['full history', 'all all'],
  ['septmber 2026', 'month year'],
  ['3 mo', 'count unit'],
  ['last six months', 'past count unit'],
  ['jan26-jun26', 'month year sep month year'],
  ['last 18 months', 'past count unit'],
  ['Next 6 Months', 'future count unit'],
  ['last 2 years', 'past count unit'],
  ['q4 2025 to q2 2026', 'quarter quarter year sep quarter quarter year'],
  ['h1 27', 'half half year'],
  ['2025 to 2027', 'year sep year'],
  ['from jan 2025 to dec 2026', 'since month year sep month year'],
  ['december 2026', 'month year'],
  ['this quarter', 'this unit'],
  ['all time', 'all all'],
  ['till dec 2027', 'until month year'],
  ['summer 2026', 'season year'],
  ['jan - jun', 'month sep month'],
  ['last 3 and next 9 months', 'past count other future count unit'],
  ['feb 2027', 'month year'],
  ['2027 q1', 'year quarter quarter'],
  ['year to date', 'ytd ytd ytd'],
  ['last quarter', 'past unit'],
  ['nov 25 - feb 26', 'month year sep month year'],
  ['06/2026', 'month other year'],
  ['since 2024', 'since year'],
  ['next 24 mo', 'future count unit'],
]

/** How the data checks compare inputs: lowercase, single spaces. */
export function normalize(input: string): string {
  return input.toLowerCase().trim().replaceAll(/\s+/gu, ' ')
}

if (import.meta.main) {
  const rows = brief.map(([typed, tags]) => {
    const input = correct(typed)
    const gold = tags.split(' ')
    if (tokenize(input).length !== gold.length) throw new Error(`"${input}" has ${tokenize(input).length} tokens`)
    return JSON.stringify({ input, gold, group: 'dev-brief' })
  })
  mkdirSync('data/dev', { recursive: true })
  writeFileSync('data/dev/brief.jsonl', `${rows.join('\n')}\n`)
  console.log(`wrote ${rows.length} rows to data/dev/brief.jsonl`)
}
