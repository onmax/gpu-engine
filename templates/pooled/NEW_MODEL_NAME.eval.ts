// How the model is trained and judged. The generators write each set the first time `loop` runs. Every set has its
// own sentence frames (its groups) and its own subjects (its vocab), so dev and test hold sentences and subjects the
// model never trained on; the opinion words and `not` are shared.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random } from 'gpu-engine'
import { decode } from './src/decode.ts'
import type { Label, Result } from './src/decode.ts'
import model from './NEW_MODEL_NAME.model.ts'

type Frames = Readonly<Record<string, readonly string[]>>

const good = ['great', 'nice', 'lovely', 'fine', 'good', 'perfect']
const bad = ['awful', 'bad', 'poor', 'broken', 'terrible', 'slow']

function pick<T>(random: Random, items: readonly T[]): T {
  const item = items[Math.floor(random() * items.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

/** Short opinions. `{subject}`, `{not}` and `{word}` are slots; `{not}` is `not` in a third of the rows. */
function opinions(frames: Frames, subjects: readonly string[], size: number) {
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const [group, frame] = pick(random, Object.entries(frames))
      const subject = pick(random, subjects)
      const negated = random() < 0.35
      const positive = random() < 0.5
      const words: string[] = []
      for (const slot of frame) {
        if (slot === '{subject}') words.push(subject)
        else if (slot === '{not}') {
          if (negated) words.push('not')
        } else if (slot === '{word}') words.push(pick(random, positive ? good : bad))
        else words.push(slot)
      }
      const gold: Label = positive !== negated ? 'positive' : 'negative'
      return { input: words.join(' '), gold, group, vocab: [subject] }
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
        {
          'train-was': ['the', '{subject}', 'was', '{not}', '{word}'],
          'train-is': ['my', '{subject}', 'is', '{not}', '{word}'],
          'train-think': ['I', 'think', 'the', '{subject}', 'is', '{not}', '{word}'],
        },
        ['soup', 'chair', 'phone', 'jacket', 'lamp', 'movie', 'bus', 'bread', 'garden', 'laptop', 'song', 'room'],
        600,
      ),
      dev: opinions(
        {
          'dev-felt': ['honestly', 'the', '{subject}', 'felt', '{not}', '{word}'],
          'dev-looks': ['this', '{subject}', 'looks', '{not}', '{word}'],
        },
        ['coffee', 'bike', 'sofa', 'camera', 'park', 'hotel'],
        120,
      ),
      test: opinions(
        {
          'test-seemed': ['our', '{subject}', 'seemed', '{not}', '{word}'],
          'test-today': ['that', '{subject}', 'is', '{not}', '{word}', 'today'],
        },
        ['tea', 'desk', 'watch', 'printer', 'beach', 'museum'],
        120,
      ),
    },
  }),
  train: { seeds: [1, 2], epochs: 12, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 30 },
  decode,
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
