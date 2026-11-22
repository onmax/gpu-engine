// How the model is trained and judged. The generators write each set the first time `loop` runs. Every set talks about
// its own domain (its group) and its own subjects (its vocab), so dev and test hold subjects the model never trained
// on; the clause words, the opinion words, `not` and `but` are shared.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random } from 'gpu-engine'
import { decode } from './src/decode.ts'
import type { Label, Result } from './src/decode.ts'
import model from './NEW_MODEL_NAME.model.ts'

const good = ['great', 'nice', 'lovely', 'fine', 'good', 'perfect']
const bad = ['awful', 'bad', 'poor', 'broken', 'terrible', 'slow']

function pick<T>(random: Random, items: readonly T[]): T {
  const item = items[Math.floor(random() * items.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

const verbs = ['was', 'is', 'seemed', 'felt']
const tails = [
  ['at', 'first'],
  ['for', 'now'],
  ['all', 'day'],
  ['this', 'week'],
  ['so', 'far'],
]

/** One clause: `the soup was not good at first`. The two-word tail keeps `but` out of reach of a 3-token window. */
function clause(random: Random, subject: string, positive: boolean, negated: boolean): string[] {
  const words = ['the', subject, pick(random, verbs)]
  if (negated) words.push('not')
  words.push(pick(random, positive ? good : bad), ...pick(random, tails))
  return words
}

/**
 * Short opinions about one domain's subjects. `not` flips a clause in about a third of the clauses. Two rows in five
 * change their mind with `but`: the clause before it says the opposite, and the label is the clause after it.
 */
function opinions(domain: string, subjects: readonly string[], size: number) {
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const subject = pick(random, subjects)
      const negated = random() < 0.35
      const positive = random() < 0.5
      const meaning = positive !== negated
      const words = clause(random, subject, positive, negated)
      const vocab = [subject]
      if (random() < 0.4) {
        const other = pick(random, subjects)
        const flip = random() < 0.35
        words.unshift(...clause(random, other, meaning === flip, flip), 'but')
        if (other !== subject) vocab.push(other)
      }
      const gold: Label = meaning ? 'positive' : 'negative'
      return { input: words.join(' '), gold, group: domain, vocab }
    })
}

/** The rule baseline: more good words than bad ones is positive. It does not see `not`. */
function rules(input: string): Result {
  let score = 0
  for (const { text } of tokenize(input)) {
    const word = text.toLowerCase()
    if (good.includes(word)) score++
    if (bad.includes(word)) score--
  }
  return score >= 0 ? 'positive' : 'negative'
}

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 1,
    minSize: { train: 600, dev: 120, test: 120 },
    generate: {
      train: opinions(
        'home',
        ['soup', 'chair', 'phone', 'jacket', 'lamp', 'movie', 'bus', 'bread', 'garden', 'laptop', 'song', 'room'],
        600,
      ),
      dev: opinions('travel', ['bike', 'hotel', 'park', 'train', 'beach', 'camera'], 120),
      test: opinions('work', ['desk', 'printer', 'meeting', 'office', 'badge', 'monitor'], 120),
    },
  }),
  train: { seeds: [1, 2, 3], epochs: 12, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 30 },
  decode,
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
