import { terms } from './search.ts'

export interface Pair {
  readonly query: string
  readonly text: string
}

const MAX_WORDS = 32

function normalize(text: string): string {
  return terms(text).slice(0, MAX_WORDS).join(' ')
}

export function parsePairs(jsonl: string): Pair[] {
  const pairs: Pair[] = []
  const lines = jsonl.split(/\r?\n/)
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i]!.trim()
    if (raw === '') continue
    const line = i + 1
    let value: unknown
    try {
      value = JSON.parse(raw)
    } catch {
      throw new Error(`Invalid pair at line ${line}: malformed JSON`)
    }
    if (typeof value !== 'object' || value === null || Array.isArray(value)) {
      throw new Error(`Invalid pair at line ${line}: expected an object`)
    }
    const query: unknown = 'query' in value ? value.query : undefined
    const text: unknown = 'text' in value ? value.text : undefined
    if (typeof query !== 'string' || typeof text !== 'string') {
      throw new Error(`Invalid pair at line ${line}: query and text must be strings`)
    }
    if (terms(query).length === 0 || terms(text).length === 0) {
      throw new Error(`Invalid pair at line ${line}: query and text must contain words`)
    }
    pairs.push({ query, text })
  }
  return pairs
}

export function groupPairs(pairs: readonly Pair[]): {
  table: { id: string; text: string }[]
  rows: { input: string; gold: string[] }[]
} {
  const table: { id: string; text: string }[] = []
  const textIds = new Map<string, string>()
  const rows: { input: string; gold: string[] }[] = []
  const queryRows = new Map<string, { row: { input: string; gold: string[] }; seenGold: Set<string> }>()

  for (const pair of pairs) {
    const input = normalize(pair.query)
    const text = normalize(pair.text)
    if (input === '' || text === '') continue

    let id = textIds.get(text)
    if (id === undefined) {
      id = String(table.length)
      textIds.set(text, id)
      table.push({ id, text })
    }

    let entry = queryRows.get(input)
    if (entry === undefined) {
      const row = { input, gold: [id] }
      entry = { row, seenGold: new Set([id]) }
      queryRows.set(input, entry)
      rows.push(row)
    } else if (!entry.seenGold.has(id)) {
      entry.seenGold.add(id)
      entry.row.gold.push(id)
    }
  }

  return { table, rows }
}

export function withoutDev(train: readonly Pair[], dev: readonly Pair[]): Pair[] {
  const devQueries = new Set<string>()
  const devTexts = new Set<string>()
  for (const pair of dev) {
    const query = normalize(pair.query)
    const text = normalize(pair.text)
    if (query !== '') devQueries.add(query)
    if (text !== '') devTexts.add(text)
  }
  return train.filter((pair) => !devQueries.has(normalize(pair.query)) && !devTexts.has(normalize(pair.text)))
}
