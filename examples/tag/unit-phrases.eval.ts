// How the model is trained and judged. The generators write each set the first time `loop` runs. Every set has its
// own sentence frames (its groups) and its own unit words (its vocab), so dev and test hold frames and units the model
// never trained on: it has to find the units from the words around them.
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { Example, Random } from 'gpu-engine'
import { decode } from './src/decode.ts'
import type { Result, Tag } from './src/decode.ts'
import model from './unit-phrases.model.ts'

/** Frame name to frame. `{amount}`, `{from}` and `{to}` are slots; every other word is tagged `none`. */
type Frames = Readonly<Record<string, string>>
/** Units of one kind, such as lengths; a phrase converts between two units of the same kind. */
type Units = readonly (readonly string[])[]

function pick<T>(random: Random, list: readonly T[]): T {
  const item = list[Math.floor(random() * list.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

/** A whole number, a decimal such as `2.5`, or a thousands figure such as `1,500`. */
function amount(random: Random): string {
  const kind = random()
  if (kind < 0.7) return String(1 + Math.floor(random() * 999))
  if (kind < 0.85) return `${Math.floor(random() * 100)}.${1 + Math.floor(random() * 9)}`
  return `${1 + Math.floor(random() * 9)},${String(Math.floor(random() * 1000)).padStart(3, '0')}`
}

/** Frame words that say where the units are; the made-up filler words never replace them. */
const cueWords = new Set(['to', 'in', 'into', 'how', 'many', 'much'])

/**
 * Frequent English words, a generic list rather than words picked from any set's frames, with no unit word of any
 * set. In train they replace frame words, so the model learns that a common word next to a unit is not part of it.
 */
const commonWords = (
  'the be and a that have it for not on with he as you do at this but his by they we say her she or an will my ' +
  'all would there their what so up out if about who get which go me when make can like no just him know take ' +
  'people your good some could them see other than then now look only come its over think also back after use our ' +
  'work well way even new want because any these give most us is are was were been has had did does said may might ' +
  'must should very more such here where why each both those again once still never always often really quite ' +
  'exactly please thanks maybe perhaps around roughly simply quickly hey ok sure tell show find need help let try ' +
  'ask got going doing done being am'
).split(' ')

/** One letter of an ASCII string, drawn as `pick` draws. */
function letter(random: Random, letters: string): string {
  return letters.charAt(Math.floor(random() * letters.length))
}

/** A made-up word such as `bekatos`, so a unit can be a word the model has never seen. */
function invented(random: Random): string {
  const syllables = 2 + Math.floor(random() * 2)
  let word = ''
  for (let index = 0; index < syllables; index++) word += letter(random, 'bdfgklmnprstvz') + letter(random, 'aeiou')
  return random() < 0.6 ? `${word}s` : word
}

/** A made-up unit of one to three made-up words, so a unit of several unseen words is tagged whole. */
function inventedUnit(random: Random): string {
  const words = random() < 0.5 ? 1 : random() < 0.6 ? 2 : 3
  return Array.from({ length: words }, () => invented(random)).join(' ')
}

/**
 * Conversion phrases from `frames` over `units`. The gold tags every token of a slot with the slot's label. With
 * `invent` above 0, each unit is replaced by one to three made-up words and each frame word other than a cue word by one made-up word, with that
 * probability, and with `common` above 0 a frame word that was not made up is replaced by a common English word with
 * that probability. The draws happen only when `invent` is above 0, so a set generated with 0 is the same as before
 * either option existed.
 */
function phrases(frames: Frames, units: Units, size: number, invent = 0, common = 0) {
  const unit = (random: Random, chosen: string) => (invent > 0 && random() < invent ? inventedUnit(random) : chosen)
  const filler = (random: Random, word: string) => {
    if (invent === 0 || cueWords.has(word)) return word
    const draw = random()
    if (draw < invent) return invented(random)
    return draw < invent + common ? pick(random, commonWords) : word
  }
  return (random: Random): Example<Result>[] =>
    Array.from({ length: size }, () => {
      const [group, frame] = pick(random, Object.entries(frames))
      const kind = pick(random, units)
      const from = unit(random, pick(random, kind))
      let to = unit(random, pick(random, kind))
      while (to === from) to = unit(random, pick(random, kind))
      const value = amount(random)
      const parts: [string, Tag][] = frame.split(' ').map((word) => {
        if (word === '{amount}') return [value, 'amount']
        if (word === '{from}') return [from, 'from']
        if (word === '{to}') return [to, 'to']
        return [filler(random, word), 'none']
      })
      const first = parts[0]
      if (first !== undefined && first[1] === 'none' && random() < 0.2) {
        parts[0] = [first[0].charAt(0).toUpperCase() + first[0].slice(1), 'none']
      }
      if (random() < 0.25) parts.push(['?', 'none'])
      const input = parts.map(([text]) => text).join(' ')
      const gold = parts.flatMap(([text, tag]) => tokenize(text).map(() => tag))
      return {
        input,
        gold,
        expect: { amount: Number(value.replaceAll(',', '')), from, to },
        group,
        vocab: [...from.split(' '), ...to.split(' ')],
      }
    })
}

/** Words the rule baseline skips when it looks for the first unit. */
const functionWords = new Set(
  'a an the is are was be it that this there what how many much of for as to in into from me you i can could please convert change turn express equals equal make give need want s do does'.split(
    ' ',
  ),
)

/** The rule baseline: numbers are amounts, the first other content word is `from`, the word after "to", "in" or "into" is `to`. */
function rules(input: string): Result {
  const number = /\d[\d,]*(?:\.\d+)?/u.exec(input)
  const words = tokenize(input).map((token) => token.text)
  const at = words.findIndex((word) => ['to', 'in', 'into'].includes(word.toLowerCase()))
  const to = at === -1 ? null : (words[at + 1] ?? null)
  const from =
    words.find((word, index) => /^\p{L}+$/u.test(word) && !functionWords.has(word.toLowerCase()) && index !== at + 1) ??
    null
  return { amount: number === null ? null : Number(number[0].replaceAll(',', '')), from, to }
}

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 1,
    minSize: { train: 4800, dev: 600, test: 600 },
    generate: {
      train: phrases(
        {
          'train-to': '{amount} {from} to {to}',
          'train-in': '{amount} {from} in {to}',
          'train-convert-to': 'convert {amount} {from} to {to}',
          'train-how-many-in': 'how many {to} in {amount} {from}',
          'train-what-is': 'what is {amount} {from} in {to}',
          'train-change-into': 'change {amount} {from} into {to}',
          'train-please-convert': 'please convert {amount} {from} into {to}',
          'train-how-much': 'how much is {amount} {from} in {to}',
          'train-equals-how-many': '{amount} {from} equals how many {to}',
          'train-turn-into': 'turn {amount} {from} into {to}',
          'train-need-in': 'i need {amount} {from} in {to}',
          'train-how-many-is': 'how many {to} is {amount} {from}',
          'train-as': '{amount} {from} as {to}',
          'train-express': 'express {amount} {from} in {to}',
          'train-from-to-amount': 'convert from {from} to {to} {amount}',
          'train-from-to-for': '{from} to {to} for {amount}',
          'train-in-to-what-is': 'in {to} what is {amount} {from}',
          'train-how-many-does-make': 'how many {to} does {amount} {from} make',
          'train-come-to': 'what does {amount} {from} come to in {to}',
          'train-quick-question': 'quick question how many {to} is {amount} {from} exactly',
          'train-got-need-answer': 'i got {amount} {from} but need the answer in {to}',
          'train-show-please': 'show {amount} {from} in {to} please',
          'train-rewrite-as': 'rewrite {amount} {from} as {to}',
          'train-value-of': 'the value of {amount} {from} in {to}',
          'train-to-from': '{to} from {amount} {from}',
          'train-calculate-for-me': 'calculate {amount} {from} in {to} for me',
          'train-roughly-there': 'roughly how many {to} are there in {amount} {from}',
          'train-how-many-equal': 'how many {to} equal {amount} {from}',
          'train-do-i-get': 'how many {to} do i get from {amount} {from}',
          'train-need-to-know-today': 'need to know {amount} {from} in {to} today',
          'train-go-from': 'go from {amount} {from} to {to}',
          'train-measured-in': '{amount} {from} measured in {to}',
          'train-if-i-have': 'if i have {amount} {from} how many {to} is that',
          'train-to-for': '{to} for {amount} {from}',
          'train-swap-for': 'swap {amount} {from} for {to}',
          'train-hey-thanks': 'hey can you turn {amount} {from} into {to} thanks',
          'train-lets-convert': "let's convert {amount} {from} to {to}",
          'train-id-like': "i'd like {amount} {from} in {to}",
        },
        [
          ['meters', 'kilometers', 'miles', 'feet', 'inches', 'yards', 'centimeters', 'km', 'cm', 'mm'],
          ['kilograms', 'kg', 'grams', 'pounds', 'ounces', 'tons', 'metric tons'],
          ['liters', 'gallons', 'cups', 'pints', 'quarts', 'fluid ounces'],
          ['acres', 'hectares', 'square meters', 'square feet'],
          ['celsius', 'fahrenheit'],
          ['seconds', 'minutes', 'hours', 'days', 'weeks', 'years'],
          ['bytes', 'kilobytes', 'megabytes', 'gigabytes'],
          ['mph', 'knots', 'km per hour'],
          ['newtons', 'kilonewtons', 'pound force'],
          ['watts', 'kilowatts', 'horsepower', 'metric horsepower'],
          ['volts', 'millivolts', 'kilovolts'],
          ['nautical miles', 'statute miles', 'light years', 'light seconds'],
        ],
        4800,
        0.5,
        0.25,
      ),
      dev: phrases(
        {
          'dev-into': '{amount} {from} into {to}',
          'dev-how-many-are-in': 'how many {to} are in {amount} {from}',
          'dev-can-you': 'can you convert {amount} {from} to {to}',
          'dev-what-are': 'what are {amount} {from} in {to}',
          'dev-is-how-many': '{amount} {from} is how many {to}',
          'dev-from-into-amount': '{from} into {to} {amount}',
          'dev-in-to-how-much': 'in {to} how much is {amount} {from}',
          'dev-whats-as': "what's {amount} {from} as {to}",
          'dev-tell-me-in': 'tell me {amount} {from} in {to}',
          'dev-will-give-me': 'how many {to} will {amount} {from} give me',
          'dev-trying-to-figure': 'i am trying to figure out how many {to} are in {amount} {from} today',
          'dev-same-as': '{amount} {from} is the same as how many {to}',
          'dev-needed-for': '{to} needed for {amount} {from}',
        },
        [
          ['furlongs', 'leagues', 'decimeters', 'sea leagues'],
          ['stones', 'milligrams', 'lb'],
          ['tablespoons', 'teaspoons', 'barrels', 'milliliters', 'cubic decimeters'],
          ['decades', 'fortnights', 'centuries'],
          ['terabytes', 'bits'],
          ['ohms', 'kiloohms', 'megaohms'],
          ['dynes', 'poundals', 'kip forces'],
          ['survey links', 'gunter links', 'perches'],
        ],
        600,
      ),
      test: phrases(
        {
          'test-in-terms-of': '{amount} {from} in terms of {to}',
          'test-how-many-would-be': 'how many {to} would {amount} {from} be',
          'test-how-many-fit-in': 'how many {to} fit in {amount} {from}',
          'test-what-number-equals': 'what number of {to} equals {amount} {from}',
          'test-whats-expressed-in': "what's {amount} {from} expressed in {to}",
          'test-tell-me-there-are': 'tell me how many {to} there are in {amount} {from}',
          'test-have-want-it-in': 'i have {amount} {from} and want it in {to}',
          'test-switch-over-to': 'switch {amount} {from} over to {to}',
          'test-units-then-amount': '{from} to {to} {amount}',
          'test-target-in': '{to} in {amount} {from}',
          'test-could-you-work-out': 'could you work out how many {to} are in {amount} {from} for me',
          'test-recipe-calls-for': 'my recipe calls for {amount} {from} so how much is that in {to}',
          'test-translate-to': 'translate {amount} {from} to {to}',
          'test-equivalent-of': 'what is the {to} equivalent of {amount} {from}',
        },
        [
          ['pascals', 'kilopascals', 'atmospheres', 'millibars', 'torr', 'millimeters of mercury'],
          ['joules', 'kilojoules', 'calories', 'electronvolts', 'therms', 'british thermal units'],
          ['hertz', 'kilohertz', 'megahertz', 'gigahertz'],
          ['rods', 'hands', 'spans', 'paces', 'ells', 'scottish ells'],
          ['picas', 'ciceros', 'agates', 'twips', 'didot points'],
          ['pennyweights', 'scruples', 'quintals', 'long hundredweights'],
          ['kibibytes', 'mebibytes', 'gibibytes', 'zettabytes', 'yottabytes'],
          ['dashes', 'pinches', 'smidgens', 'dessert spoons', 'coffee mugs', 'wine glasses'],
          ['degrees', 'radians', 'gradians', 'full turns', 'right angles'],
        ],
        600,
      ),
    },
  }),
  train: { seeds: [1, 2, 3, 4], epochs: 12, batch: 16, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
  metric: (pred, gold) => (pred.amount === gold.amount && pred.from === gold.from && pred.to === gold.to ? 1 : 0),
  decode,
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
