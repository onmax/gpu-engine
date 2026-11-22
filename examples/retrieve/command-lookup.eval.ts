// How the model is trained and judged. The table in data/table.jsonl is the list of commands a request is matched to.
// The generators write each set the first time `loop` runs: requests for one command that swap its words for synonyms
// or a whole alias (paraphrases.ts), sometimes in another order and sometimes with a typo, in sentence frames each set
// has to itself (its groups) and with filler words each set has to itself (its vocab). Gold is the command's id.
import { readFileSync } from 'node:fs'
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random, TableRow } from 'gpu-engine'
import { aliases, synonyms } from './paraphrases.ts'
import { decode } from './src/decode.ts'
import type { Result } from './src/decode.ts'
import model from './command-lookup.model.ts'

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

/** One slip of the keyboard in a word of five letters or more: a letter dropped, doubled, or swapped with the next. */
function typo(random: Random, word: string): string {
  const at = 1 + Math.floor(random() * (word.length - 2))
  const kind = random()
  if (kind < 1 / 3) return word.slice(0, at) + word.slice(at + 1)
  if (kind < 2 / 3) return word.slice(0, at) + word.charAt(at) + word.slice(at)
  return word.slice(0, at) + word.charAt(at + 1) + word.charAt(at) + word.slice(at + 2)
}

/** The words of one request for `row`: an alias, or the row's words each swapped for a synonym half the time. */
function paraphrase(random: Random, row: TableRow): string[] {
  const whole = aliases[row.id]
  let said =
    whole !== undefined && random() < 0.3
      ? words(pick(random, whole))
      : words(row.text).flatMap((word) => {
          const other = synonyms[word]
          return other !== undefined && random() < 0.5 ? words(pick(random, other)) : [word]
        })
  if (said.length > 1 && random() < 0.2) said = said.toReversed()
  const long = said.flatMap((word, index) => (word.length >= 5 ? [index] : []))
  if (long.length > 0 && random() < 0.25) {
    const index = pick(random, long)
    said = said.map((word, at) => (at === index ? typo(random, word) : word))
  }
  return said
}

/** Requests for one command each. `{row}` is the paraphrased command and `{filler}` one of the set's filler words. */
function requests(frames: Frames, fillers: readonly string[], size: number) {
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const [group, frame] = pick(random, Object.entries(frames))
      const row = pick(random, table)
      const filler = pick(random, fillers)
      const said = paraphrase(random, row)
      const text = frame.flatMap((slot) => (slot === '{row}' ? said : slot === '{filler}' ? [filler] : [slot]))
      return { input: text.join(' '), gold: [row.id], group, vocab: [filler] }
    })
}

/** The rule baseline: the command sharing the most words with the request, the first in the table on a tie. */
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
    seed: 7,
    minSize: { train: 2400, dev: 300, test: 300 },
    generate: {
      train: requests(
        {
          'train-bare': ['{row}', '{filler}'],
          'train-how': ['how', 'do', 'I', '{row}', '{filler}'],
          'train-please': ['please', '{row}', '{filler}'],
          'train-need': ['I', 'need', '{row}', '{filler}'],
          'train-can': ['can', 'you', '{filler}', '{row}'],
        },
        ['now', 'quickly', 'again', 'here', 'today', 'already'],
        2400,
      ),
      dev: requests(
        {
          'dev-help': ['help', 'me', '{row}', '{filler}'],
          'dev-where': ['where', 'is', '{filler}', '{row}'],
          'dev-bare': ['{filler}', '{row}'],
        },
        ['soon', 'later', 'maybe'],
        300,
      ),
      test: requests(
        {
          'test-would': ['would', 'you', '{row}', '{filler}'],
          'test-let': ['let', 'me', '{filler}', '{row}'],
          'test-thanks': ['{row}', '{filler}', 'thanks'],
        },
        ['instantly', 'kindly', 'presently'],
        300,
      ),
    },
  }),
  train: { seeds: [1, 2], epochs: 30, batch: 16, learningRate: 0.01, warmup: 0.1, budgetSeconds: 50, negatives: 6 },
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  decode,
  baselines: { overlap },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
  table: 'data/table.jsonl',
})
