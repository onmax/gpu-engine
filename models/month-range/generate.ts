// The data generator: month range phrases with one tag per token. Every set draws from the same phrase patterns.
// What differs per set: the words wrapped around a phrase (its `vocab`), and the phrases themselves, since an input
// goes to the one set its hash names. So dev and the sealed set hold only inputs train never saw.
import { tokenize } from 'gpu-engine'
import type { Example, Random } from 'gpu-engine'
import { brief, normalize } from './brief.ts'
import { edge } from './edge.ts'
import { decode } from './src/decode.ts'
import type { Result, Tag } from './src/decode.ts'
import { correct } from './src/spell.ts'

/** One or more tokens with one tag. `glue` joins it to the piece before without a space. */
interface Piece {
  text: string
  tag: Tag
  glue?: boolean
}

type Kind = 'train' | 'dev' | 'held'

const p = (text: string, tag: Tag, glue = false): Piece => ({ text, tag, glue })

function pick<T>(random: Random, list: readonly T[]): T {
  const item = list[Math.floor(random() * list.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}
const chance = (random: Random, probability: number) => random() < probability
const int = (random: Random, min: number, max: number) => min + Math.floor(random() * (max - min + 1))

const MONTHS = 'january february march april may june july august september october november december'.split(' ')
const SEASONS = ['spring', 'summer', 'autumn', 'fall', 'winter']
const NUMBER_WORDS =
  'one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(
    ' ',
  )
const COMPOUND_COUNTS: readonly (readonly [string, string])[] = [
  ['twenty', 'four'],
  ['thirty', 'six'],
  ['forty', 'eight'],
]
const COUNTS = [1, 2, 3, 3, 4, 5, 6, 6, 6, 8, 9, 10, 12, 12, 12, 13, 15, 18, 18, 24, 24, 26, 30, 36, 48, 52, 60]
const UNITS = {
  month: ['months', 'months', 'months', 'month', 'mo', 'mos', 'mths', 'mth', 'm'],
  year: ['years', 'years', 'year', 'yrs', 'yr', 'y'],
  quarter: ['quarters', 'quarters', 'quarter', 'qtrs', 'qtr', 'q'],
}
const PAST = ['last', 'last', 'last', 'last', 'past', 'past', 'previous', 'prev', 'prior', 'trailing', 'rolling', 'lst']
const FUTURE = ['next', 'next', 'next', 'next', 'coming', 'upcoming', 'following', 'nxt']
const DASHES = ['-', '-', '–', '\u2014']
const SEPARATORS = ['to', 'to', 'through', 'thru', 'until', 'till']
const NOISE = (
  'hello banana stock warehouse supplier demand forecast item sku order pallet truck price what why help test ' +
  'foo bar blue fast green product details chart table export weekly daily container shipment asdf qwerty ok'
).split(' ')

/** Words wrapped around a phrase. Each set has its own, listed as the row's `vocab`. */
const WRAPPERS: Readonly<Record<Kind, { before: readonly string[]; after: readonly string[] }>> = {
  train: { before: ['show', 'show me', 'display', 'give me', 'i want', 'view'], after: ['please', 'only', '.'] },
  dev: { before: ['see', 'let me see', 'period', 'set'], after: ['pls', 'thanks', '?'] },
  held: { before: ['i need', 'open', 'load', 'can i get'], after: ['thx', '!', 'window'] },
}
const SHARED = new Set(['i', 'me', 'can', '.', '?', '!'])

/** A made-up word such as `bekato`: something typed around a range that means nothing. */
function invented(random: Random): string {
  let word = ''
  for (let at = int(random, 2, 3); at > 0; at--)
    word += pick(random, 'bdfgklmnprstvz'.split('')) + pick(random, 'aeiou'.split(''))
  return chance(random, 0.4) ? word + pick(random, 'snrtl'.split('')) : word
}
function junk(random: Random): Piece {
  for (;;) {
    const word = chance(random, 0.6) ? invented(random) : pick(random, NOISE)
    // A made-up word the spelling repair would turn into a real one is not junk.
    if (correct(word) === word) return p(word, 'other')
  }
}

function unit(random: Random): Piece {
  const kind = random()
  return p(pick(random, kind < 0.72 ? UNITS.month : kind < 0.9 ? UNITS.year : UNITS.quarter), 'unit')
}

function count(random: Random): Piece[] {
  if (chance(random, 0.16)) {
    if (chance(random, 0.16)) {
      const [tens, ones] = pick(random, COMPOUND_COUNTS)
      if (chance(random, 0.5)) return [p(tens, 'count'), p('-', 'other', true), p(ones, 'count', true)]
      return [p(tens, 'count'), p(ones, 'count')]
    }
    return [p(pick(random, NUMBER_WORDS), 'count')]
  }
  return [p(String(chance(random, 0.75) ? pick(random, COUNTS) : int(random, 1, 60)), 'count')]
}

/** A count and its unit: "6 months", "6m", or the count alone. */
function amount(random: Random, bare: number): Piece[] {
  const number = count(random)
  if (chance(random, bare)) return number
  const word = unit(random)
  word.glue = DIGITS.test(number[0]!.text) && chance(random, word.text.length <= 3 ? 0.5 : 0.08)
  return [...number, word]
}
const DIGITS = /^\d+$/u

function relative(random: Random): Piece[] {
  const kind = random()
  const lead = chance(random, 0.25) ? [p(pick(random, ['the', 'for the', 'in the', 'over the']), 'other')] : []
  if (kind < 0.34) return [...lead, p(pick(random, PAST), 'past'), ...amount(random, 0.1)]
  if (kind < 0.58) return [...lead, p(pick(random, FUTURE), 'future'), ...amount(random, 0.1)]
  if (kind < 0.64) {
    const sign = chance(random, 0.5) ? p('-', 'past') : p('+', 'future')
    const qty = [p(String(pick(random, COUNTS)), 'count', true), unit(random)]
    qty[1]!.glue = chance(random, qty[1]!.text.length <= 3 ? 0.75 : 0.1)
    return [sign, ...qty]
  }
  if (kind < 0.72) {
    const allLead = chance(random, 0.2) ? [p('all', 'other')] : []
    return [...allLead, ...amount(random, 0)]
  }
  if (kind < 0.79) return [...amount(random, 0), p(pick(random, ['back', 'ago']), 'past')]
  if (kind < 0.84) return [...amount(random, 0), p(pick(random, ['ahead', 'forward', 'forward', 'onward']), 'future')]
  const link = p(pick(random, ['and', 'and', 'and', '+', '&', ',', 'plus', 'then']), 'other')
  const first = [p(pick(random, PAST), 'past'), ...amount(random, 0.6)]
  const second = [p(pick(random, FUTURE), 'future'), ...amount(random, 0.15)]
  const joins = chance(random, 0.85) ? [link] : []
  return chance(random, 0.85) ? [...lead, ...first, ...joins, ...second] : [...lead, ...second, ...joins, ...first]
}

/** "this year", "next quarter", "last month", "past year": a direction and a unit, no count. */
function calendar(random: Random): Piece[] {
  const kind = random()
  const word = p(pick(random, ['year', 'year', 'year', 'years', 'quarter', 'month', 'yr', 'qtr']), 'unit')
  if (kind < 0.05) return [now(random)]
  if (kind < 0.12) {
    const first = chance(random, 0.6) ? p(pick(random, PAST), 'past') : p('this', 'this')
    const sep = p(pick(random, ['and', 'to', 'through', '-', '+']), 'sep')
    return [first, word, sep, p(pick(random, FUTURE), 'future'), { ...word }]
  }
  if (kind < 0.38) return [p(pick(random, ['this', 'this', 'current']), 'this'), word]
  if (kind < 0.44) return [p('the', 'other'), p('current', 'this'), word]
  if (kind < 0.7) return [p(pick(random, PAST), 'past'), word]
  return [p(pick(random, FUTURE), 'future'), word]
}

function monthName(random: Random): string {
  const name = pick(random, MONTHS)
  if (chance(random, 0.55)) return name.slice(0, 3)
  return name === 'september' && chance(random, 0.25) ? 'sept' : name
}

/** A year: four digits, or two after something that makes it a year, such as a month name. */
function year(random: Random, short: number): Piece[] {
  const value = int(random, 2018, 2034)
  if (!chance(random, short)) return [p(String(value), 'year')]
  const two = p(String(value).slice(2), 'year')
  return chance(random, 0.2) ? [p("'", 'other'), { ...two, glue: true }] : [two]
}

function glued(pieces: Piece[], probability: number, random: Random): Piece[] {
  if (pieces[0] !== undefined && chance(random, probability)) pieces[0].glue = true
  return pieces
}

type PartKind = 'month' | 'numeric' | 'quarter' | 'half' | 'season' | 'year'

/** One named period, with its year when `withYear`. */
function part(random: Random, kind: PartKind, withYear: boolean): Piece[] {
  switch (kind) {
    case 'month': {
      const name = p(monthName(random), 'month')
      if (!withYear) return [name]
      if (chance(random, 0.06)) return [...year(random, 0), name]
      const comma = chance(random, 0.05) ? [p(',', 'other', true)] : []
      const of = comma.length === 0 && chance(random, 0.04) ? [p('of', 'other')] : []
      return [name, ...comma, ...of, ...glued(year(random, 0.3), comma.length + of.length === 0 ? 0.12 : 0, random)]
    }
    case 'numeric': {
      const value = int(random, 1, 12)
      const month = p(chance(random, 0.5) ? String(value).padStart(2, '0') : String(value), 'month')
      const slash = p(pick(random, ['/', '/', '/', '-', '.']), 'other', true)
      if (chance(random, 0.25)) return [...year(random, 0), slash, { ...month, glue: true }]
      return [month, slash, ...glued(year(random, 0.25), 1, random)]
    }
    case 'quarter':
    case 'half': {
      const half = kind === 'half'
      const number = String(int(random, 1, half ? 2 : 4))
      const letter = half ? 'h' : 'q'
      const style = random()
      let pieces: Piece[]
      if (style < 0.62) pieces = [p(letter, kind), p(number, kind, !chance(random, 0.06))]
      else if (style < 0.72) pieces = [p(number, kind), p(letter, kind, true)]
      else if (style < 0.86) {
        const ordinal = ['first', 'second', 'third', 'fourth'][Number(number) - 1]!
        pieces = [p(ordinal, kind), p(half ? 'half' : 'quarter', kind)]
      } else if (style < 0.93) {
        const suffix = ['st', 'nd', 'rd', 'th'][Number(number) - 1]!
        pieces = [p(number, kind), p(suffix, kind, true), p(half ? 'half' : pick(random, ['quarter', 'qtr']), kind)]
      } else pieces = [p(half ? 'half' : 'quarter', kind), p(number, kind)]
      if (!withYear) return pieces
      const wordy = style >= 0.72
      if (chance(random, 0.15)) return [...year(random, 0), ...glued(pieces, wordy ? 0 : 0.3, random)]
      const of = wordy && chance(random, 0.4) ? [p('of', 'other')] : []
      return [...pieces, ...of, ...glued(year(random, wordy ? 0 : 0.3), wordy || style >= 0.62 ? 0 : 0.1, random)]
    }
    case 'season': {
      const name = p(pick(random, SEASONS), 'season')
      if (!withYear) return [name]
      return [name, ...(chance(random, 0.06) ? [p('of', 'other')] : []), ...year(random, 0.12)]
    }
    case 'year':
      if (chance(random, 0.14)) {
        const yr = year(random, 0.5)
        return [p('fy', 'other'), ...glued(yr, 0.65, random)]
      }
      break
  }
  return year(random, 0)
}

function partKind(random: Random): PartKind {
  const kind = random()
  if (kind < 0.46) return 'month'
  if (kind < 0.56) return 'numeric'
  if (kind < 0.72) return 'quarter'
  if (kind < 0.8) return 'half'
  if (kind < 0.87) return 'season'
  return 'year'
}

const now = (random: Random) => p(pick(random, ['now', 'today', 'present']), 'this')

function single(random: Random): Piece[] {
  const kind = partKind(random)
  const lead = chance(random, 0.12) ? [p(pick(random, ['in', 'for', 'during', 'the', 'all of']), 'other')] : []
  return [...lead, ...part(random, kind, kind === 'year' || kind === 'numeric' || chance(random, 0.8))]
}

function range(random: Random): Piece[] {
  const kind = partKind(random)
  const shape = random()
  const wordy = chance(random, 0.55)
  const yearless = kind !== 'year' && kind !== 'numeric'
  const first = part(random, kind, !yearless || shape < 0.5)
  const second = chance(random, 0.06) && kind !== 'year' ? [now(random)] : part(random, kind, !yearless || shape < 0.85)
  if (kind === 'year' && chance(random, 0.12) && second[0] !== undefined) second[0].text = second[0].text.slice(2)
  if (chance(random, 0.07)) return [p('between', 'other'), ...first, p('and', 'sep'), ...second]
  const from = chance(random, 0.14) ? [p('from', 'since')] : []
  if (wordy || from.length > 0) return [...from, ...first, p(pick(random, SEPARATORS), 'sep'), ...second]
  const tight = chance(random, 0.6)
  const dash = p(chance(random, 0.06) ? '..' : pick(random, DASHES), 'sep', tight)
  return [...first, dash, ...glued(second, tight ? 1 : 0, random)]
}

function open(random: Random): Piece[] {
  const style = random()
  if (style < 0.1) {
    const dir = chance(random, 0.5)
    const lead = dir
      ? p(pick(random, ['since', 'from', 'starting']), 'since')
      : p(pick(random, ['until', 'till', 'to']), 'until')
    const relWord = dir ? pick(random, ['last', 'this', 'previous']) : pick(random, ['next', 'this'])
    const relDir = p(relWord, relWord === 'this' ? 'this' : dir ? 'past' : 'future')
    const word = p(pick(random, ['year', 'quarter', 'month']), 'unit')
    return [lead, relDir, word]
  }
  const kind = partKind(random)
  const period = part(random, kind, kind === 'year' || kind === 'numeric' || chance(random, 0.85))
  if (style < 0.45) {
    const word = pick(random, ['since', 'since', 'from', 'starting', 'starting from', 'as of', 'beginning'])
    const tail = chance(random, 0.08) ? [p(pick(random, ['to', 'until', 'till']), 'sep'), now(random)] : []
    return [p(word, 'since'), ...period, ...tail]
  }
  if (style < 0.55) return [...period, p(pick(random, ['onwards', 'onward', 'on', 'and later']), 'since')]
  if (style < 0.61) return [...period, p(pick(random, ['to', 'until', 'till', '-']), 'sep'), now(random)]
  const word = pick(random, ['until', 'until', 'till', 'to', 'through', 'thru', 'up to', 'ending', 'up until'])
  return [p(word, 'until'), ...period]
}

function fixed(random: Random): Piece[] {
  if (chance(random, 0.35)) {
    return [p(pick(random, ['ytd', 'ytd', 'year to date', 'year-to-date', 'yr to date', 'years to date']), 'ytd')]
  }
  const everything = [
    'full history',
    'full history',
    'all history',
    'all time',
    'all',
    'everything',
    'entire history',
    'whole history',
    'all data',
    'max',
    'all available',
    'complete history',
    'full range',
    'all of it',
    'the full history',
    'entire range',
  ]
  return [p(pick(random, everything), 'all')]
}

function noise(random: Random): Piece[] {
  const kind = random()
  if (kind < 0.25) return [p(String(int(random, 0, 199)), 'other')]
  if (kind < 0.55) return [junk(random), p(String(int(random, 1, 99)), 'other')]
  return Array.from({ length: int(random, 1, 4) }, () =>
    chance(random, 0.15) ? p(String(int(random, 0, 999)), 'other') : junk(random),
  )
}

const PATTERNS: readonly (readonly [name: string, weight: number, make: (random: Random) => Piece[]])[] = [
  ['relative', 0.3, relative],
  ['calendar', 0.07, calendar],
  ['single', 0.17, single],
  ['range', 0.24, range],
  ['open', 0.12, open],
  ['fixed', 0.05, fixed],
  ['noise', 0.05, noise],
]

/**
 * One typo inside a word of five letters or more. The first letter stays. The row's input is the typo after the
 * spelling repair of src/spell.ts, as the model reads it at run time; its `expect` comes from the phrase before the
 * typo, so a typo the repair misses or gets wrong counts against the model and the oracle alike.
 */
function typo(random: Random, word: string): string {
  const at = int(random, 1, word.length - 2)
  const kind = random()
  if (kind < 0.35) return word.slice(0, at) + word.slice(at + 1)
  if (kind < 0.6) return word.slice(0, at) + word[at + 1] + word[at] + word.slice(at + 2)
  if (kind < 0.8) return word.slice(0, at) + word[at] + word.slice(at)
  return word.slice(0, at) + pick(random, 'aeioursnt'.split('')) + word.slice(at + 1)
}

function recase(random: Random, pieces: Piece[]): void {
  const style = random()
  for (const [at, piece] of pieces.entries()) {
    const named = piece.tag === 'month' || piece.tag === 'season' || piece.tag === 'quarter' || piece.tag === 'half'
    if (style < 0.04) piece.text = piece.text.toUpperCase()
    else if (style < 0.34 && named) piece.text = piece.text.charAt(0).toUpperCase() + piece.text.slice(1)
    else if (style >= 0.34 && style < 0.42 && at === 0)
      piece.text = piece.text.charAt(0).toUpperCase() + piece.text.slice(1)
    else if (style >= 0.42 && style < 0.52) {
      piece.text = piece.text.replaceAll(/\b\p{L}/gu, (letter) => letter.toUpperCase())
    }
  }
}

/** Two letter runs or two digit runs glued together would read as one token, so those keep their space. */
function unglue(pieces: Piece[]): void {
  for (const [at, piece] of pieces.entries()) {
    const before = pieces[at - 1]?.text.at(-1) ?? ' '
    const after = piece.text.charAt(0)
    const same = (/\p{L}/u.test(before) && /\p{L}/u.test(after)) || (/\d/u.test(before) && /\d/u.test(after))
    if (same) piece.glue = false
  }
}

function join(pieces: readonly Piece[]): string {
  return pieces.map((piece, at) => (at === 0 || piece.glue === true ? '' : ' ') + piece.text).join('')
}

/** FNV-1a of the normalized input: which set an input belongs to. */
function bucket(input: string): number {
  let hash = 2166136261
  for (const char of normalize(input)) hash = Math.imul(hash ^ (char.codePointAt(0) ?? 0), 16777619) >>> 0
  return hash % 5
}
const BUCKETS: Readonly<Record<Kind, readonly number[]>> = { train: [0, 1, 2], dev: [3], held: [4] }
const blocked = new Set([...brief, ...edge].map(([input]) => normalize(correct(input))))

/** `size` rows of one set. Dev and the sealed set hold each input once; train keeps repeats, as real use has. */
export function phrases(kind: Kind, size: number) {
  return (random: Random): Example<Result>[] => {
    const rows: Example<Result>[] = []
    const seen = new Set<string>()
    const wrappers = WRAPPERS[kind]
    while (rows.length < size) {
      let draw = random()
      const [name, , make] = PATTERNS.find(([, weight]) => (draw -= weight) < 0) ?? PATTERNS[0]!
      const pieces = make(random)
      const wrap: string[] = []
      if (chance(random, 0.2)) wrap.push(pick(random, wrappers.before))
      if (wrap.length > 0) pieces.unshift(p(wrap[0]!, 'other'))
      if (chance(random, 0.12)) {
        wrap.push(pick(random, wrappers.after))
        pieces.push(p(wrap.at(-1)!, 'other', /^\p{P}$/u.test(wrap.at(-1)!) && chance(random, 0.7)))
      }
      if (name !== 'noise' && chance(random, 0.1)) {
        if (chance(random, 0.5)) pieces.unshift(junk(random))
        else pieces.push(junk(random))
      }
      recase(random, pieces)
      unglue(pieces)
      const clean = join(pieces)
      const gold = pieces.flatMap((piece) => tokenize(piece.text).map(() => piece.tag))
      if (tokenize(clean).length !== gold.length) throw new Error(`pieces of "${clean}" merge into other tokens`)
      const expect = decode(gold, clean)
      if (chance(random, 0.15)) {
        const long = pieces.filter((piece) => piece.tag !== 'other' && /^\p{L}{5,}$/u.test(piece.text))
        if (long.length > 0) {
          const piece = pick(random, long)
          piece.text = typo(random, piece.text)
        }
      }
      const input = correct(join(pieces))
      const key = normalize(input)
      if (blocked.has(key) || !BUCKETS[kind].includes(bucket(input))) continue
      if (kind !== 'train' && seen.has(key)) continue
      seen.add(key)
      rows.push({
        input,
        gold,
        expect,
        group: `${kind}-${name}${wrap.length > 0 ? '-wrapped' : ''}`,
        vocab: wrap.flatMap((words) => words.split(' ')).filter((word) => !SHARED.has(word)),
      })
    }
    return rows
  }
}
