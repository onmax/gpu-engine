// How the model is trained and judged. The table in data/table.jsonl is the list of rows a query is matched to. The
// generators write each set the first time `loop` runs: requests for one row, in sentence frames each set has to
// itself (its groups), with filler words each set has to itself (its vocab), so dev and test ask in ways the model
// never trained on. A request names a dish by its words or by the plural of its ingredient, and some name a second
// dish they do not want with `instead of` or `not ... but`, words every set shares. Gold is the id of the row asked for.
import { readFileSync } from 'node:fs'
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random, TableRow } from 'gpu-engine'
import { decode } from './src/decode.ts'
import type { Result } from './src/decode.ts'
import model from './NEW_MODEL_NAME.model.ts'

type Frames = Readonly<Record<string, readonly string[]>>

function tableRow(line: string): TableRow {
  const row: unknown = JSON.parse(line)
  if (typeof row !== 'object' || row === null || !('id' in row) || !('text' in row)) {
    throw new Error('data/table.jsonl: every line must be { "id": string, "text": string }')
  }
  const { id, text } = row
  if (typeof id !== 'string' || typeof text !== 'string') {
    throw new Error('data/table.jsonl: every line must be { "id": string, "text": string }')
  }
  return { id, text }
}

const table: readonly TableRow[] = readFileSync(new URL('data/table.jsonl', import.meta.url), 'utf8')
  .split('\n')
  .filter((line) => line.trim() !== '')
  .map(tableRow)

function pick<T>(random: Random, items: readonly T[]): T {
  const item = items[Math.floor(random() * items.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

function words(text: string): string[] {
  return tokenize(text).map((token) => token.text.toLowerCase())
}

/** The plural of each ingredient: a request may say `soup with tomatoes` for the row `tomato soup`. */
const plurals: ReadonlyMap<string, string> = new Map([
  ['tomato', 'tomatoes'],
  ['onion', 'onions'],
  ['pea', 'peas'],
  ['mushroom', 'mushrooms'],
  ['potato', 'potatoes'],
  ['bean', 'beans'],
  ['egg', 'eggs'],
  ['apple', 'apples'],
  ['cherry', 'cherries'],
  ['carrot', 'carrots'],
  ['lemon', 'lemons'],
  ['banana', 'bananas'],
])

/** How a request names a row: its own words, or its dish with the plural ingredient (`soup with tomatoes`). */
function dish(random: Random, row: TableRow): string[] {
  const [ingredient = '', kind = ''] = words(row.text)
  const plural = plurals.get(ingredient)
  return plural !== undefined && random() < 0.5 ? [kind, 'with', plural] : [ingredient, kind]
}

/**
 * Requests for one table row. `{row}` is how the request names it and `{filler}` one of the set's own filler words. A
 * frame with `{other}` also names a second row, the one not wanted: only the words next to each name tell them apart.
 */
function requests(frames: Frames, fillers: readonly string[], size: number) {
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const [group, frame] = pick(random, Object.entries(frames))
      const row = pick(random, table)
      const other = pick(
        random,
        table.filter(({ id }) => id !== row.id),
      )
      const filler = pick(random, fillers)
      const text = frame.flatMap((slot) =>
        slot === '{row}'
          ? dish(random, row)
          : slot === '{other}'
            ? dish(random, other)
            : slot === '{filler}'
              ? [filler]
              : [slot],
      )
      return { input: text.join(' '), gold: [row.id], group, vocab: [filler] }
    })
}

/** The rule baseline: the row sharing the most words with the request, the first on a tie. */
function overlap(input: string): Result {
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

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 1,
    minSize: { train: 400, dev: 80, test: 80 },
    generate: {
      train: requests(
        {
          'train-want': ['I', 'want', '{filler}', '{row}'],
          'train-give': ['give', 'me', '{row}', '{filler}'],
          'train-instead': ['{row}', 'instead', 'of', '{other}', '{filler}'],
          'train-not': ['not', '{other}', 'but', '{row}', '{filler}'],
        },
        ['now', 'quickly', 'again', 'too', 'tonight', 'here'],
        400,
      ),
      dev: requests(
        {
          'dev-like': ['I', 'would', 'like', '{row}', '{filler}'],
          'dev-instead': ['{filler}', 'bring', '{row}', 'instead', 'of', '{other}'],
        },
        ['soon', 'later'],
        80,
      ),
      test: requests(
        {
          'test-can': ['can', 'I', 'have', '{row}', '{filler}'],
          'test-not': ['for', '{filler}', 'not', '{other}', 'but', '{row}'],
        },
        ['lunch', 'dinner'],
        80,
      ),
    },
  }),
  train: { seeds: [1, 2, 3], epochs: 15, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 30, negatives: 6 },
  decode,
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  baselines: { overlap },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
  table: 'data/table.jsonl',
})
