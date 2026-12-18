import { terms } from './search.ts'

export interface Section {
  readonly title: readonly string[]
  readonly words: readonly string[]
}

/** One section per level-two heading of a Markdown file. */
export function splitSections(markdown: string): Section[] {
  return markdown
    .split(/^## /m)
    .slice(1)
    .map((section) => {
      const [heading, ...body] = section.split('\n')
      return { title: terms(heading!), words: terms(body.join(' ')) }
    })
}

export function sectionText({ title, words }: Section, count: number) {
  return [...title, ...words].slice(0, count).join(' ')
}

/** A heading and each of its longer words, with every section they name as a right answer. */
export function headingRows(sections: readonly Section[]) {
  const targets = new Map<string, string[]>()
  for (const [i, { title }] of sections.entries()) {
    for (const input of new Set([title.join(' '), ...title.filter((word) => word.length > 3)])) {
      const ids = targets.get(input) ?? []
      ids.push(String(i))
      targets.set(input, ids)
    }
  }
  return Array.from(targets, ([input, gold]) => ({ input, gold }))
}

export interface Probe {
  readonly group: string
  readonly query: string
  readonly expected: number
}

/** Queries of a set, each bound to the one section its heading names. Queries a map was fitted on are left out. */
export function readProbes(jsonl: string, sections: readonly Section[], fitted: ReadonlySet<string>) {
  const probes: Probe[] = []
  let excluded = 0
  for (const line of jsonl.split('\n')) {
    if (!line.trim()) continue
    const row: Record<string, unknown> = JSON.parse(line)
    const [heading, group, query] = [String(row['heading']), String(row['group']), String(row['query'])]
    const key = terms(heading).join(' ')
    const matches = sections.flatMap((section, i) => (section.title.join(' ') === key ? [i] : []))
    if (matches.length !== 1) throw new Error(`${matches.length} sections for heading: ${heading}`)
    if (fitted.has(terms(query).join(' '))) excluded++
    else probes.push({ group, query, expected: matches[0]! })
  }
  return { probes, excluded }
}

/** Exact two-sided sign test over the queries where exactly one of two methods is right. */
export function signTest(wins: number, losses: number) {
  const n = wins + losses
  let term = 0.5 ** n
  let tail = 0
  for (let i = 0; i <= Math.min(wins, losses); i++) {
    tail += term
    term = (term * (n - i)) / (i + 1)
  }
  return Math.min(1, 2 * tail)
}

/** Rows right at 1 when a row takes the fused answer if its BM25 score is at most the cut, and BM25's otherwise. */
export function gatedHits(rows: readonly GateRow[], cut: number) {
  return rows.filter((row) => (row.best <= cut ? row.fused : row.lexical)).length
}

export interface GateRow {
  readonly best: number
  readonly lexical: boolean
  readonly fused: boolean
}

/** The cut with the most rows right at 1, the lowest on a tie. -1 never leaves BM25. */
export function pickCut(rows: readonly GateRow[], cuts: readonly number[]) {
  let choice = -1
  for (const cut of cuts) if (gatedHits(rows, cut) > gatedHits(rows, choice)) choice = cut
  return choice
}
