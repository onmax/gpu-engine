// How the model is trained and judged. The generators write each set the first time `loop` runs. Every set has its
// own sentence frames (its groups) and its own people's names (its vocab), so dev and test hold sentences and names the
// model never trained on; the items, the numbers and the words before an item are shared.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random } from 'gpu-engine'
import { decode } from './src/decode.ts'
import type { Result, Tag } from './src/decode.ts'
import model from './NEW_MODEL_NAME.model.ts'

type Frames = Readonly<Record<string, readonly string[]>>

const items = [
  'apples',
  'pens',
  'chairs',
  'cups',
  'books',
  'boxes',
  'lamps',
  'plates',
  'shirts',
  'eggs',
  'keys',
  'mugs',
]
const modifiers = ['more', 'extra', 'spare', 'small', 'big', 'old', 'new', 'clean']

function pick<T>(random: Random, list: readonly T[]): T {
  const item = list[Math.floor(random() * list.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

/** Sentences about a count of items. `{name}`, `{count}` and `{item}` are slots; a modifier goes before half the items. */
function sentences(frames: Frames, names: readonly string[], size: number) {
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const [group, frame] = pick(random, Object.entries(frames))
      const name = pick(random, names)
      const words: [string, Tag][] = []
      for (const slot of frame) {
        if (slot === '{name}') words.push([name, 'other'])
        else if (slot === '{count}') words.push([String(2 + Math.floor(random() * 98)), 'count'])
        else if (slot === '{item}') {
          if (random() < 0.5) words.push([pick(random, modifiers), 'other'])
          words.push([pick(random, items), 'item'])
        } else words.push([slot, 'other'])
      }
      return { input: words.map(([word]) => word).join(' '), gold: words.map(([, tag]) => tag), group, vocab: [name] }
    })
}

/** The rule baseline: the first number is the count and the word after it is the item. */
function rules(input: string): Result {
  const words = tokenize(input).map((token) => token.text)
  const at = words.findIndex((word) => /^\p{Nd}+$/u.test(word))
  if (at === -1) return { count: null, item: null }
  return { count: Number(words[at]), item: words[at + 1] ?? null }
}

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 1,
    minSize: { train: 600, dev: 120, test: 120 },
    generate: {
      train: sentences(
        {
          'train-bought': ['{name}', 'bought', '{count}', '{item}'],
          'train-need': ['{name}', 'needs', '{count}', '{item}', 'for', 'the', 'party'],
          'train-left': ['{name}', 'has', '{count}', '{item}', 'left'],
          'train-pack': ['pack', '{count}', '{item}', 'for', '{name}'],
          'train-sold': ['{name}', 'sold', '{count}', '{item}', 'to', 'the', 'shop'],
          'train-bring': ['bring', '{count}', '{item}', 'to', '{name}'],
        },
        ['Ana', 'Ben', 'Chloe', 'Dara', 'Eli', 'Fay', 'Gus', 'Hana', 'Ivo', 'Jade'],
        600,
      ),
      dev: sentences(
        {
          'dev-wants': ['{name}', 'wants', '{count}', '{item}'],
          'dev-add': ['add', '{count}', '{item}', 'to', 'the', 'list', 'for', '{name}'],
        },
        ['Kai', 'Lena', 'Milo', 'Nora'],
        120,
      ),
      test: sentences(
        {
          'test-found': ['{name}', 'found', '{count}', '{item}', 'today'],
          'test-order': ['please', 'order', '{count}', '{item}', 'for', '{name}'],
        },
        ['Omar', 'Pia', 'Quinn', 'Rosa'],
        120,
      ),
    },
  }),
  train: { seeds: [1, 2], epochs: 12, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 30 },
  decode,
  metric: (pred, gold) => (pred.count === gold.count && pred.item === gold.item ? 1 : 0),
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
