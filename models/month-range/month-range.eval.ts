// How the model is trained and judged. generate.ts writes each set the first time `loop` runs; brief.ts holds the
// dev set written by hand. SPEC.md says how the sets differ.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import { phrases } from './generate.ts'
import { assemble, decode, monthOf } from './src/decode.ts'
import type { Result, Tag } from './src/decode.ts'
import model from './month-range.model.ts'

const tagged = (words: string, tag: Tag) => words.split(' ').map((word): [string, Tag] => [word, tag])
const WORDS: ReadonlyMap<string, Tag> = new Map([
  ...tagged('last past previous prior', 'past'),
  ...tagged('next coming upcoming following', 'future'),
  ...tagged('this current now today', 'this'),
  ...tagged('months month mo years year yr quarters', 'unit'),
  ...tagged('january february march april may june july august september october november december', 'month'),
  ...tagged('jan feb mar apr jun jul aug sep sept oct nov dec', 'month'),
  ...tagged('one two three four five six seven eight nine ten eleven twelve', 'count'),
  ...tagged('spring summer autumn fall winter', 'season'),
  ...tagged('to through - – \u2014', 'sep'),
  ...tagged('since from', 'since'),
  ...tagged('until till', 'until'),
  ...tagged('all full history everything', 'all'),
  ...tagged('q', 'quarter'),
  ...tagged('h', 'half'),
  ...tagged('ytd', 'ytd'),
])

/** Apply the promoted word-list rules without model tag repair. */
function rules(input: string): Result {
  const tokens = tokenize(input)
  const words = tokens.map((token) => token.text.toLowerCase())
  const tags = words.map((word, at): Tag => {
    if (!/^\d+$/u.test(word)) return WORDS.get(word) ?? 'other'
    if (word.length === 4) {
      // The baseline ignores a year following an invalid numeric month.
      const month = words[at - 2] ?? ''
      if (words[at - 1] === '/' && /^\d+$/u.test(month) && monthOf(month) === null) return 'other'
      return 'year'
    }
    const before = words[at - 1]
    if (before === 'q') return 'quarter'
    return before === 'h' ? 'half' : 'count'
  })
  return assemble(tags, tokens)
}

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 1,
    minSize: { train: 20_000, dev: 40, test: 2000 },
    generate: {
      train: phrases('train', 20_000),
      dev: phrases('dev', 2000),
      // The first 2,000 rows were the sealed set that two promotions read. SPEC.md reports both.
      test: (random) => phrases('held', 4000)(random).slice(2000),
    },
  }),
  train: { seeds: [1, 2, 3], epochs: 12, batch: 16, learningRate: 0.008, warmup: 0.1, budgetSeconds: 180 },
  decode,
  metric: (pred, gold) => (JSON.stringify(pred) === JSON.stringify(gold) ? 1 : 0),
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
