// The evaluation of the minimal retrieve model. The table is an input in data/table.jsonl; the generators write
// noisy copies of its rows (shuffled, a word sometimes dropped, one filler word from the set's own list), so no two
// sets share an input. Gold is the id of the copied row.
import { readFileSync } from 'node:fs'
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random, RetrieveMatch } from 'gpu-engine'

const table: { id: string; text: string }[] = readFileSync(new URL('data/table.jsonl', import.meta.url), 'utf8')
  .split('\n')
  .filter((line) => line.trim() !== '')
  .map((line) => JSON.parse(line))

function words(text: string): string[] {
  return tokenize(text).map((token) => token.text.toLowerCase())
}

function queries(count: number, fillers: readonly string[]) {
  return (random: Random): Example<string>[] =>
    Array.from({ length: count }, () => {
      const row = table[Math.floor(random() * table.length)] ?? { id: '', text: '' }
      const tokens = words(row.text)
      if (tokens.length > 1 && random() < 0.4) tokens.splice(Math.floor(random() * tokens.length), 1)
      if (random() < 0.5) tokens.reverse()
      tokens.splice(Math.floor(random() * (tokens.length + 1)), 0, fillers[Math.floor(random() * fillers.length)] ?? '')
      return { input: tokens.join(' '), gold: [row.id] }
    })
}

/** The row sharing the most words with the input, the first on a tie. */
function overlap(input: string): string {
  const seen = new Set(words(input))
  let best = table[0]?.id ?? ''
  let most = -1
  for (const row of table) {
    const shared = words(row.text).filter((word) => seen.has(word)).length
    if (shared > most) {
      most = shared
      best = row.id
    }
  }
  return best
}

export default defineEval<string, string, readonly RetrieveMatch[]>({
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<string>({
    seed: 3,
    minSize: { train: 120, dev: 30, test: 30 },
    generate: {
      train: queries(120, ['please', 'now', 'the']),
      dev: queries(30, ['quickly', 'my']),
      test: queries(30, ['kindly', 'this']),
    },
  }),
  train: { seeds: [1], epochs: 25, batch: 8, learningRate: 0.02, warmup: 0.1, budgetSeconds: 20, negatives: 6 },
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  decode: (raw) => raw[0]?.id ?? '',
  baselines: { overlap },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
  table: 'data/table.jsonl',
})
