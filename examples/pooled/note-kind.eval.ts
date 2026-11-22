// How the model is trained and judged. The generators write each set the first time `loop` runs. Every set has its
// own sentence frames (its groups) and its own nouns (its vocab), so dev and test hold frames and objects the model
// never trained on. The cue words (question words, `please`, `can you`, the verbs) are shared, but each set combines
// them in other frames, and many frames break the surface rule: questions without a question mark, polite requests
// phrased as questions, statements that start with a question word.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random } from 'gpu-engine'
import { decode } from './src/decode.ts'
import type { Label, Result } from './src/decode.ts'
import model from './note-kind.model.ts'

/** One template family: its label, its words with `{slots}`, and how often it ends in a question mark. */
interface Frame {
  readonly label: Label
  readonly words: string
  readonly mark: number
}

type Frames = Readonly<Record<string, Frame>>

/** Verbs and their past tense. Shared by every set. */
const verbs: ReadonlyMap<string, string> = new Map([
  ['send', 'sent'],
  ['check', 'checked'],
  ['bring', 'brought'],
  ['fix', 'fixed'],
  ['clean', 'cleaned'],
  ['move', 'moved'],
  ['open', 'opened'],
  ['close', 'closed'],
  ['print', 'printed'],
  ['return', 'returned'],
  ['charge', 'charged'],
  ['wash', 'washed'],
  ['pack', 'packed'],
  ['sign', 'signed'],
  ['label', 'labelled'],
  ['empty', 'emptied'],
])

/** States a thing can be in, after `is` or `was`. Shared by every set. */
const states = ['ready', 'broken', 'open', 'full', 'late', 'clean', 'empty', 'missing', 'dry', 'new', 'cold', 'heavy']

/** Words that fit `how ... the thing looks`. Shared by every set. */
const looks = ['clean', 'new', 'nice', 'old', 'small', 'big', 'odd', 'shiny']

function pick<T>(random: Random, items: readonly T[]): T {
  const item = items[Math.floor(random() * items.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

/**
 * Short notes from `frames` with nouns from `nouns`. Each row picks a label, then a frame of that label. Slots:
 * `{n}` and `{n2}` two different nouns, `{v}` a verb, `{past}` its past tense, `{state}` and `{look}` an adjective.
 */
function notes(frames: Frames, nouns: readonly string[], size: number) {
  const entries = Object.entries(frames)
  const labels: readonly Label[] = ['question', 'request', 'statement']
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const label = pick(random, labels)
      const [group, frame] = pick(
        random,
        entries.filter(([, candidate]) => candidate.label === label),
      )
      const noun = pick(random, nouns)
      let other = pick(random, nouns)
      while (other === noun) other = pick(random, nouns)
      const verb = pick(random, [...verbs.keys()])
      const words = frame.words.split(' ').map((word) => {
        if (word === '{n}') return noun
        if (word === '{n2}') return other
        if (word === '{v}') return verb
        if (word === '{past}') return verbs.get(verb) ?? verb
        if (word === '{state}') return pick(random, states)
        if (word === '{look}') return pick(random, looks)
        return word
      })
      let input = words.join(' ')
      if (random() < 0.2) input = input.charAt(0).toUpperCase() + input.slice(1)
      if (random() < frame.mark) input += '?'
      const vocab = frame.words.includes('{n2}') ? [noun, other] : [noun]
      return { input, gold: label, group, vocab }
    })
}

const questionWords = ['what', 'where', 'when', 'who', 'whom', 'whose', 'why', 'how', 'which']
const imperatives = [
  ...verbs.keys(),
  'tell',
  'give',
  'take',
  'put',
  'call',
  'turn',
  'stop',
  'remember',
  'make',
  'let',
  'get',
  'keep',
  'go',
]

/** The rule baseline: a question mark or a leading question word is a question, a leading verb or `please` a request. */
function rules(input: string): Result {
  const words = tokenize(input).map(({ text }) => text.toLowerCase())
  const first = words[0] ?? ''
  if (words.includes('?') || questionWords.includes(first)) return 'question'
  if (imperatives.includes(first) || words.includes('please')) return 'request'
  return 'statement'
}

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 7,
    minSize: { train: 1200, dev: 240, test: 240 },
    generate: {
      train: notes(
        {
          'train-q-where': { label: 'question', words: 'where is the {n}', mark: 0.7 },
          'train-q-wrong': { label: 'question', words: 'what is wrong with the {n}', mark: 0.6 },
          'train-q-when': { label: 'question', words: 'when will the {n} be {state}', mark: 0.6 },
          'train-q-who': { label: 'question', words: 'who took my {n}', mark: 0.6 },
          'train-q-is': { label: 'question', words: 'is the {n} {state}', mark: 0.5 },
          'train-q-did': { label: 'question', words: 'did you {v} the {n}', mark: 0.5 },
          'train-q-done': { label: 'question', words: 'are you done with the {n}', mark: 0.5 },
          'train-q-has': { label: 'question', words: 'has the {n} been {past}', mark: 0.5 },
          'train-q-which': { label: 'question', words: 'which {n} is yours', mark: 0.6 },
          'train-q-why': { label: 'question', words: 'why did you {v} the {n}', mark: 0.6 },
          'train-q-know': { label: 'question', words: 'do you know where the {n} is', mark: 0.5 },
          'train-r-please': { label: 'request', words: 'please {v} the {n}', mark: 0 },
          'train-r-end': { label: 'request', words: '{v} the {n} please', mark: 0 },
          'train-r-lunch': { label: 'request', words: '{v} the {n} before lunch', mark: 0 },
          'train-r-can': { label: 'request', words: 'can you {v} the {n}', mark: 0.5 },
          'train-r-could': { label: 'request', words: 'could you {v} my {n}', mark: 0.5 },
          'train-r-need': { label: 'request', words: 'I need you to {v} the {n}', mark: 0 },
          'train-r-forget': { label: 'request', words: "don't forget to {v} the {n}", mark: 0 },
          'train-r-would': { label: 'request', words: 'would you {v} the {n} for me', mark: 0.5 },
          'train-s-is': { label: 'statement', words: 'the {n} is {state}', mark: 0 },
          'train-s-yesterday': { label: 'statement', words: 'I {past} the {n} yesterday', mark: 0 },
          'train-s-mess': { label: 'statement', words: 'what a mess the {n} is', mark: 0 },
          'train-s-came': { label: 'statement', words: 'when I came back the {n} was {state}', mark: 0 },
          'train-s-again': { label: 'statement', words: 'you {past} the {n} again', mark: 0 },
          'train-s-nobody': { label: 'statement', words: 'nobody knows where the {n} is', mark: 0 },
          'train-s-asked': { label: 'statement', words: 'she asked if the {n} was {state}', mark: 0 },
          'train-s-lucky': { label: 'statement', words: 'how lucky that the {n} was {state}', mark: 0 },
        },
        [
          'box',
          'key',
          'lamp',
          'report',
          'ticket',
          'bike',
          'kettle',
          'folder',
          'charger',
          'umbrella',
          'laptop',
          'invoice',
          'jacket',
          'printer',
          'parcel',
          'oven',
          'form',
          'badge',
          'mug',
          'chair',
          'plant',
          'sofa',
          'cable',
          'ladder',
          'receipt',
          'scarf',
          'bucket',
          'drill',
          'tent',
          'camera',
        ],
        1200,
      ),
      dev: notes(
        {
          'dev-q-morning': { label: 'question', words: 'was the {n} {state} this morning', mark: 0.5 },
          'dev-q-still': { label: 'question', words: 'do you still have my {n}', mark: 0.5 },
          'dev-q-why': { label: 'question', words: 'why is the {n} {state}', mark: 0.6 },
          'dev-q-put': { label: 'question', words: 'where did you put the {n}', mark: 0.6 },
          'dev-r-today': { label: 'request', words: 'can you please {v} the {n} today', mark: 0.5 },
          'dev-r-when': { label: 'request', words: '{v} my {n} when you can', mark: 0 },
          'dev-r-want': { label: 'request', words: 'I want you to {v} the {n}', mark: 0 },
          'dev-r-pleasecould': { label: 'request', words: 'please could you {v} the {n}', mark: 0.3 },
          'dev-s-night': { label: 'statement', words: 'my {n} was {state} last night', mark: 0 },
          'dev-s-week': { label: 'statement', words: 'we {past} the {n} this week', mark: 0 },
          'dev-s-looks': { label: 'statement', words: 'how {look} the {n} looks', mark: 0 },
          'dev-s-mystery': { label: 'statement', words: 'why the {n} broke is a mystery', mark: 0 },
        },
        [
          'wallet',
          'blender',
          'poster',
          'battery',
          'helmet',
          'suitcase',
          'notebook',
          'fan',
          'heater',
          'stapler',
          'towel',
          'sink',
        ],
        240,
      ),
      test: notes(
        {
          'test-q-both': { label: 'question', words: 'are the {n} and the {n2} {state}', mark: 0.5 },
          'test-q-anyone': { label: 'question', words: 'has anyone {past} the {n}', mark: 0.5 },
          'test-q-happened': { label: 'question', words: 'what happened to the {n}', mark: 0.6 },
          'test-q-car': { label: 'question', words: 'is there a {n} in the car', mark: 0.5 },
          'test-r-tonight': { label: 'request', words: 'will you {v} the {n} tonight', mark: 0.5 },
          'test-r-and': { label: 'request', words: '{v} the {n} and the {n2}', mark: 0 },
          'test-r-sure': { label: 'request', words: 'please make sure the {n} is {state}', mark: 0 },
          'test-r-someone': { label: 'request', words: 'could someone {v} the {n}', mark: 0.5 },
          'test-s-went': { label: 'statement', words: 'where the {n} went nobody knows', mark: 0 },
          'test-s-again': { label: 'statement', words: 'my {n} is {state} again', mark: 0 },
          'test-s-friday': { label: 'statement', words: 'they {past} the {n} on friday', mark: 0 },
          'test-s-nice': { label: 'statement', words: 'what a nice {n} you have', mark: 0 },
        },
        [
          'backpack',
          'mirror',
          'guitar',
          'toaster',
          'envelope',
          'radio',
          'blanket',
          'scanner',
          'vase',
          'shelf',
          'jar',
          'cooler',
        ],
        240,
      ),
    },
  }),
  train: { seeds: [1, 2, 3, 4], epochs: 12, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 40 },
  metric: (pred, gold) => (pred === gold ? 1 : 0),
  decode,
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
