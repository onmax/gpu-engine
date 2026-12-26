// Turns the tags into a range that does not depend on today's date. The eval scores this result, and the shipped
// entry returns it; `resolve` in ./resolve.ts then does the date arithmetic for a given current month.
import { tokenize } from 'gpu-engine'
import type model from '../month-range.model.ts'
import { closest, repair } from './spell.ts'

export type Tag = (typeof model)['head']['labels'][number]
export type Unit = 'month' | 'quarter' | 'year'

/** Months `from` to `to` (1 to 12) of one year. Winter runs to 14, February of the next year. `year` is null when the text names none. */
export interface Part {
  readonly year: number | null
  readonly from: number
  readonly to: number
}

/** A calendar period counted from the current one: `{ unit: 'year', offset: 1 }` is next year, `{ unit: 'month', offset: 0 }` is now. */
export interface Calendar {
  readonly unit: Unit
  readonly offset: number
}

export type Anchor = Part | Calendar

export interface Result {
  /** Months back from the current month, as in "last 6 months". */
  readonly past: number | null
  /** Months ahead of the current month, as in "next 12 months". */
  readonly future: number | null
  /** The named periods in text order: none, one, or the first and the last. */
  readonly parts: readonly Anchor[]
  /** `since`: only the start of a single part counts. `until`: only its end. */
  readonly open: 'since' | 'until' | null
  readonly ytd: boolean
  readonly all: boolean
}

const MONTHS = [
  'january',
  'february',
  'march',
  'april',
  'may',
  'june',
  'july',
  'august',
  'september',
  'october',
  'november',
  'december',
]
const MONTH_LOOKUP: ReadonlyMap<string, number> = (() => {
  const map = new Map<string, number>([['sept', 9]])
  for (const [index, name] of MONTHS.entries()) {
    const number = index + 1
    map.set(name, number)
    map.set(name.slice(0, 3), number)
  }
  return map
})()

const SEASONS: ReadonlyMap<string, readonly [number, number]> = new Map([
  ['spring', [3, 5]],
  ['summer', [6, 8]],
  ['autumn', [9, 11]],
  ['fall', [9, 11]],
  ['winter', [12, 14]],
])
const SEASON_NAMES: readonly string[] = [...SEASONS.keys()]

const NUMBERS: ReadonlyMap<string, number> = new Map([
  ['one', 1],
  ['two', 2],
  ['three', 3],
  ['four', 4],
  ['five', 5],
  ['six', 6],
  ['seven', 7],
  ['eight', 8],
  ['nine', 9],
  ['ten', 10],
  ['eleven', 11],
  ['twelve', 12],
  ['thirteen', 13],
  ['fourteen', 14],
  ['fifteen', 15],
  ['sixteen', 16],
  ['seventeen', 17],
  ['eighteen', 18],
  ['nineteen', 19],
  ['twenty', 20],
  ['thirty', 30],
  ['forty', 40],
  ['fifty', 50],
  ['sixty', 60],
  ['seventy', 70],
  ['eighty', 80],
  ['ninety', 90],
])
const NUMBER_NAMES: readonly string[] = [...NUMBERS.keys()]

const ORDINALS: ReadonlyMap<string, number> = new Map([
  ['first', 1],
  ['second', 2],
  ['third', 3],
  ['fourth', 4],
])
const ORDINAL_NAMES: readonly string[] = [...ORDINALS.keys()]

const UNIT_MONTHS: Readonly<Record<Unit, number>> = { month: 1, quarter: 3, year: 12 }
const DIGITS = /^\d+$/u
const COUNT_UNIT = /^(?:months?|mo|mos|mths?|m|years?|yrs?|y|quarters?|qtrs?|q)$/iu
const NUMERIC_SEP = /^[/.-]$/u
const DECIMAL_FRAC = /^(?:\d{1,3}|\d{5,})$/u
const SHORT_UNITS = 'days?|weeks?|wks?'
const SHORT_UNIT = new RegExp(`^(?:${SHORT_UNITS})$`, 'iu')
const ONE_UNIT = /^(?:month|year|yr|quarter|qtr)$/iu
const FISCAL = /^(?:fiscal|financial|calendar)$/iu
const LETTER_OR_MARK = /^[\p{L}\p{M}]$/u
const DIGIT_OR_MARK = /^[\p{Nd}\p{M}]$/u
const MARK = /^\p{M}$/u
const EMPTY_TAGS: readonly Tag[] = []

/** The most tokens `decode` reads by position: the 24 the model tags (`input.max`) and the 2 after them. */
export const HEAD_TOKENS = 26
const SUSPECT_SOURCE = `\\d[\\s\\u0085]*[/.,-][\\s\\u0085]*(?:'[\\s\\u0085]*)?(?=\\d)|(?:${SHORT_UNITS})(?![a-z])`
/**
 * Found in every text where `invalidDate` or `uncountable` is true. Both need digits, one of `/.-,` and digits with
 * only spaces and an apostrophe between, or a day or week word. Token boundaries around a word match are verified by
 * the caller so the regex stays prefix-scannable.
 */
export const SUSPECT = new RegExp(SUSPECT_SOURCE, 'iu')
const TAIL_SUSPECT = new RegExp(SUSPECT_SOURCE, 'giu')

/** The start of a long text that holds its first `HEAD_TOKENS` tokens, or the whole text when it is not longer. */
export function headOf(text: string): string {
  for (let size = 256; size < text.length; size *= 16) {
    const tokens = tokenize(text.slice(0, size))
    // The slice can end inside a word or a surrogate pair. That changes its last token, and with it where the one before ends.
    if (tokens.length > HEAD_TOKENS + 1) return text.slice(0, tokens[HEAD_TOKENS - 1]!.end)
  }
  return text
}

/**
 * Consume whole endpoints so the dash between two dates cannot join their inner numbers.
 * Returns `-1` when an invalid date is found, else the token index where scanning would continue if more tokens follow.
 */
function scanDates(
  tokens: ReturnType<typeof tokenize>,
  tags: readonly Tag[],
  tagOffset = 0,
  startAt = 1,
  stopAtIncomplete = false,
): number {
  let at = startAt
  for (; at + 1 < tokens.length; at++) {
    const separator = tokens[at]!.text
    if (!NUMERIC_SEP.test(separator)) continue
    const left = tokens[at - 1]!.text
    const end = tokens[at + 1]!.text === "'" ? at + 2 : at + 1
    if (end >= tokens.length) return stopAtIncomplete ? at : tokens.length
    const right = tokens[end]!.text
    if (!DIGITS.test(left) || !DIGITS.test(right)) continue
    // A dash can join years (2026-27) or follow a complete period (Jan '26 - 06/27).
    if (separator === '-' && tags[at + tagOffset - 1] === 'year') {
      const beforeYear = tokens[at - 2]?.text === "'" ? at - 3 : at - 2
      if (tags[end + tagOffset] === 'year' || tags[beforeYear + tagOffset] === 'month') continue
    }
    if (left.length === 4 && right.length <= 2) {
      if (monthOf(right) === null) return -1
    } else if (left.length <= 2 && yearOf(right) !== null) {
      if (monthOf(left) === null) return -1
    } else continue
    at = end + 1
  }
  return at
}

/** A count the result cannot hold, since it counts whole months: "1.5 years", "90 days". `fix` repairs a word not yet repaired. */
function uncountable(tokens: ReturnType<typeof tokenize>, fix: (word: string) => string): boolean {
  return tokens.some((token, at) => {
    const count = tokens[at - 1]
    if (count === undefined) return false
    // The repair neither changes a day or week word nor makes one.
    if (SHORT_UNIT.test(token.text)) return numberOf(fix(count.text)) !== null
    const point = tokens[at - 2]
    if (point?.text !== '.' && point?.text !== ',') return false
    const whole = tokens[at - 3]
    if (point.end !== count.start || whole?.end !== point.start || !DIGITS.test(whole.text)) return false
    // Four digits after the point are a year, as in "01.2026 m".
    return DECIMAL_FRAC.test(count.text) && COUNT_UNIT.test(fix(token.text))
  })
}

function isSpaceCode(code: number): boolean {
  if (code === 32 || (code >= 9 && code <= 13)) return true
  if (code < 0x85) return false
  return (
    code === 0x85 ||
    code === 0xa0 ||
    code === 0x1680 ||
    (code >= 0x2000 && code <= 0x200a) ||
    code === 0x2028 ||
    code === 0x2029 ||
    code === 0x202f ||
    code === 0x205f ||
    code === 0x3000
  )
}

function isAsciiDigit(code: number): boolean {
  return code >= 48 && code <= 57
}

function isAsciiLetter(code: number): boolean {
  const lower = code | 32
  return lower >= 97 && lower <= 122
}

function isChainSepCode(code: number): boolean {
  return code === 44 || code === 45 || code === 46 || code === 47
}

function skipSpaceForward(text: string, pos: number): number {
  let at = pos
  while (at < text.length && isSpaceCode(text.charCodeAt(at))) at++
  return at
}

function skipSpaceBackward(text: string, pos: number): number {
  let at = pos
  while (at > 0 && isSpaceCode(text.charCodeAt(at - 1))) at--
  return at
}

function codePointBefore(text: string, pos: number): { point: number; units: number } {
  const lo = text.charCodeAt(pos - 1)
  if (lo >= 0xdc00 && lo <= 0xdfff && pos >= 2) {
    const hi = text.charCodeAt(pos - 2)
    if (hi >= 0xd800 && hi <= 0xdbff) {
      return { point: ((hi - 0xd800) << 10) + (lo - 0xdc00) + 0x10000, units: 2 }
    }
  }
  return { point: lo, units: 1 }
}

function isLetterOrMarkBefore(text: string, pos: number): boolean {
  if (pos <= 0) return false
  const lo = text.charCodeAt(pos - 1)
  if (lo < 0x80) return isAsciiLetter(lo)
  return LETTER_OR_MARK.test(String.fromCodePoint(codePointBefore(text, pos).point))
}

function isLetterOrMarkAt(text: string, pos: number): boolean {
  if (pos >= text.length) return false
  const code = text.charCodeAt(pos)
  if (code < 0x80) return isAsciiLetter(code)
  return LETTER_OR_MARK.test(String.fromCodePoint(text.codePointAt(pos)!))
}

function hasMarkAt(text: string, pos: number): boolean {
  if (pos >= text.length) return false
  const code = text.charCodeAt(pos)
  if (code < 0x80) return false
  return MARK.test(String.fromCodePoint(text.codePointAt(pos)!))
}

function skipDigitTokenForward(text: string, pos: number): number {
  let at = pos
  while (at < text.length) {
    const code = text.charCodeAt(at)
    if (isAsciiDigit(code)) {
      at++
      continue
    }
    if (code < 0x80 || isSpaceCode(code)) break
    const point = text.codePointAt(at)!
    if (!DIGIT_OR_MARK.test(String.fromCodePoint(point))) break
    at += point > 0xffff ? 2 : 1
  }
  return at
}

function findDigitTokenStart(text: string, pos: number, minStart: number): number {
  let at = pos
  while (at > minStart) {
    const code = text.charCodeAt(at - 1)
    if (isAsciiDigit(code)) {
      at--
      continue
    }
    if (code < 0x80 || isSpaceCode(code)) break
    const prev = codePointBefore(text, at)
    if (!DIGIT_OR_MARK.test(String.fromCodePoint(prev.point))) break
    at -= prev.units
  }
  return at
}

function extendChainAfterDigits(text: string, afterDigits: number): number {
  let pos = afterDigits
  let end = afterDigits
  while (pos < text.length) {
    const sepAt = skipSpaceForward(text, pos)
    if (sepAt >= text.length || !isChainSepCode(text.charCodeAt(sepAt))) break
    let next = sepAt + 1
    if (hasMarkAt(text, next)) break
    next = skipSpaceForward(text, next)
    if (next < text.length && text.charCodeAt(next) === 39) {
      next++
      if (hasMarkAt(text, next)) break
      next = skipSpaceForward(text, next)
    }
    if (next >= text.length || !isAsciiDigit(text.charCodeAt(next))) break
    pos = skipDigitTokenForward(text, next)
    end = pos
  }
  return end
}

function extendChainFromDigit(text: string, digitAt: number): number {
  return extendChainAfterDigits(text, skipDigitTokenForward(text, digitAt))
}

function extendChainAfterSep(text: string, start: number): number {
  let next = skipSpaceForward(text, start)
  if (next < text.length && text.charCodeAt(next) === 39) {
    next++
    if (hasMarkAt(text, next)) return start
    next = skipSpaceForward(text, next)
  }
  if (next >= text.length || !isAsciiDigit(text.charCodeAt(next))) return start
  return extendChainFromDigit(text, next)
}

function extendChainAfterApostrophe(text: string, start: number): number {
  const next = skipSpaceForward(text, start)
  if (next >= text.length || !isAsciiDigit(text.charCodeAt(next))) return start
  return extendChainFromDigit(text, next)
}

function endsWithDecimal(tokens: ReturnType<typeof tokenize>): boolean {
  const count = tokens.length
  if (count < 3) return false
  const whole = tokens[count - 3]!
  const point = tokens[count - 2]!
  const frac = tokens[count - 1]!
  return (
    (point.text === '.' || point.text === ',') &&
    whole.end === point.start &&
    point.end === frac.start &&
    DIGITS.test(whole.text) &&
    DECIMAL_FRAC.test(frac.text)
  )
}

function hasFollowingCountUnit(whole: string, pos: number): boolean {
  const start = skipSpaceForward(whole, pos)
  if (start >= whole.length) return false
  const code = whole.charCodeAt(start)
  if (code < 0x80) {
    if (!isAsciiLetter(code)) return false
    let end = start + 1
    while (end < whole.length && isAsciiLetter(whole.charCodeAt(end))) end++
    if (end === whole.length || whole.charCodeAt(end) < 0x80) {
      return end - start <= 12 && COUNT_UNIT.test(repair(whole.slice(start, end)))
    }
  }
  let end = Math.min(whole.length, start + 32)
  if (end < whole.length && whole.charCodeAt(end) >= 0xdc00 && whole.charCodeAt(end) <= 0xdfff) end++
  const tokens = tokenize(whole.slice(start, end))
  const first = tokens[0]
  if (first === undefined) return false
  if (end < whole.length && first.end >= end - start - 2) return false
  return COUNT_UNIT.test(repair(first.text))
}

function isCountBefore(whole: string, headEnd: number, headTokens: ReturnType<typeof tokenize>, pos: number): boolean {
  const prevEnd = skipSpaceBackward(whole, pos)
  if (prevEnd === 0) return false
  if (prevEnd === headEnd) {
    const last = headTokens.at(-1)
    return last !== undefined && numberOf(last.text) !== null
  }
  const code = whole.charCodeAt(prevEnd - 1)
  if (code < 0x80) {
    if (isAsciiDigit(code)) {
      let start = prevEnd - 1
      while (start > headEnd && isAsciiDigit(whole.charCodeAt(start - 1))) start--
      if (start === headEnd || whole.charCodeAt(start - 1) < 0x80) return true
      // Walk past any combining marks; a preceding digit (ASCII or \p{Nd}) joins into a non-pure-ASCII digit token.
      let check = start
      while (check > headEnd) {
        const before = whole.charCodeAt(check - 1)
        if (before < 0x80) return !isAsciiDigit(before)
        const prev = codePointBefore(whole, check)
        const ch = String.fromCodePoint(prev.point)
        if (!MARK.test(ch)) return !DIGIT_OR_MARK.test(ch)
        check -= prev.units
      }
      return true
    }
    if (isAsciiLetter(code)) {
      let start = prevEnd - 1
      while (start > headEnd && isAsciiLetter(whole.charCodeAt(start - 1))) start--
      if (start === headEnd || !isLetterOrMarkBefore(whole, start)) {
        return prevEnd - start <= 16 && numberOf(repair(whole.slice(start, prevEnd))) !== null
      }
    } else {
      return false
    }
  }
  // Non-ASCII character inside or adjacent to the preceding token.
  let start = prevEnd
  while (start > headEnd && !isSpaceCode(whole.charCodeAt(start - 1))) {
    const prev = codePointBefore(whole, start)
    start -= prev.units
    if (prevEnd - start >= 32 && !MARK.test(String.fromCodePoint(prev.point))) break
  }
  const tokens = tokenize(whole.slice(start, prevEnd))
  const last = tokens.at(-1)
  if (last === undefined) return false
  // A single token spanning an un-bounded >= 32-char slice is too long to be a word number (digits already handled).
  if (tokens.length === 1 && start > headEnd && !isSpaceCode(whole.charCodeAt(start - 1))) return false
  return numberOf(repair(last.text)) !== null
}

function hasBadBoundary(
  whole: string,
  headEnd: number,
  headTokens: ReturnType<typeof tokenize>,
  tags: readonly Tag[],
  resumeAt: number,
): number {
  if (endsWithDecimal(headTokens) && hasFollowingCountUnit(whole, headEnd)) return -1
  const h = headTokens.length
  const lastText = headTokens[h - 1]?.text
  if (lastText === undefined) return headEnd
  let chainEnd = headEnd
  if (DIGITS.test(lastText)) {
    const adjacentDot = headEnd < whole.length && (whole.charCodeAt(headEnd) === 46 || whole.charCodeAt(headEnd) === 44)
    if (resumeAt <= h || adjacentDot) {
      const nextAt = skipSpaceForward(whole, headEnd)
      if (adjacentDot || (nextAt < whole.length && isChainSepCode(whole.charCodeAt(nextAt)))) {
        chainEnd = extendChainAfterDigits(whole, headEnd)
      }
    }
  } else if (NUMERIC_SEP.test(lastText) || lastText === ',') {
    const adjacentDecimal =
      (lastText === '.' || lastText === ',') &&
      h >= 2 &&
      headTokens[h - 2]!.end === headTokens[h - 1]!.start &&
      DIGITS.test(headTokens[h - 2]!.text) &&
      headEnd < whole.length &&
      isAsciiDigit(whole.charCodeAt(headEnd))
    if ((resumeAt <= h && NUMERIC_SEP.test(lastText)) || adjacentDecimal) {
      chainEnd = extendChainAfterSep(whole, headEnd)
    }
  } else if (lastText === "'" && resumeAt <= h && h >= 2 && NUMERIC_SEP.test(headTokens[h - 2]!.text)) {
    chainEnd = extendChainAfterApostrophe(whole, headEnd)
  }
  if (chainEnd === headEnd) return headEnd
  const repairedEnd = headTokens[h - 1]!.end
  const keep = Math.min(h, 5)
  const base = h - keep
  const tailTokens = tokenize(whole.slice(headEnd, chainEnd)).map((token) => ({
    text: token.text,
    start: token.start + repairedEnd,
    end: token.end + repairedEnd,
  }))
  const combined = [...headTokens.slice(base), ...tailTokens]
  if (scanDates(combined, tags, base, resumeAt - base) === -1) return -1
  if (uncountable(combined, repair)) return -1
  if (endsWithDecimal(combined) && hasFollowingCountUnit(whole, chainEnd)) return -1
  return chainEnd
}

function hasBadTail(
  whole: string,
  headEnd: number,
  headTokens: ReturnType<typeof tokenize>,
  tags: readonly Tag[],
  resumeAt: number,
): boolean {
  const tailStart = hasBadBoundary(whole, headEnd, headTokens, tags, resumeAt)
  if (tailStart === -1) return true
  TAIL_SUSPECT.lastIndex = tailStart
  let match: RegExpExecArray | null
  while ((match = TAIL_SUSPECT.exec(whole)) !== null) {
    const mStart = match.index
    if (isAsciiDigit(whole.charCodeAt(mStart))) {
      const chainStart = findDigitTokenStart(whole, mStart, tailStart)
      const chainEnd = extendChainFromDigit(whole, mStart)
      const chainTokens = tokenize(whole.slice(chainStart, chainEnd))
      if (scanDates(chainTokens, EMPTY_TAGS) === -1) return true
      if (endsWithDecimal(chainTokens) && hasFollowingCountUnit(whole, chainEnd)) return true
      if (chainEnd > TAIL_SUSPECT.lastIndex) TAIL_SUSPECT.lastIndex = chainEnd
    } else {
      const mEnd = mStart + match[0].length
      if (mEnd < whole.length && isLetterOrMarkAt(whole, mEnd)) continue
      if (mStart > headEnd && isLetterOrMarkBefore(whole, mStart)) continue
      if (isCountBefore(whole, headEnd, headTokens, mStart)) return true
    }
  }
  return false
}

/** "full year" names the current year, where the `all` tag alone would mean the full history. */
function wholePeriod(labels: Tag[], tokens: ReturnType<typeof tokenize>): void {
  if (labels.some((tag) => tag !== 'all' && tag !== 'unit' && tag !== 'other')) return
  const unit = labels.indexOf('unit')
  const at = FISCAL.test(tokens[unit - 1]?.text ?? '') ? unit - 2 : unit - 1
  if (labels[at] !== 'all' || !ONE_UNIT.test(tokens[unit]!.text)) return
  for (const [index, tag] of labels.entries()) if (tag === 'all') labels[index] = index === at ? 'this' : 'other'
}

export function monthOf(text: string): number | null {
  if (DIGITS.test(text)) {
    const month = Number(text)
    return month >= 1 && month <= 12 ? month : null
  }
  const word = text.toLowerCase()
  const exact = MONTH_LOOKUP.get(word)
  if (exact !== undefined) return exact
  if (word.length >= 4) {
    let match = -1
    for (const [index, name] of MONTHS.entries()) {
      if (name.startsWith(word)) {
        if (match !== -1) {
          match = -1
          break
        }
        match = index + 1
      }
    }
    if (match !== -1) return match
  }
  const name = closest(word, MONTHS)
  return name === null ? null : MONTHS.indexOf(name) + 1
}

function yearOf(text: string): number | null {
  if (!DIGITS.test(text)) return null
  if (text.length === 4) return Number(text)
  return text.length === 2 ? 2000 + Number(text) : null
}

function numberOf(text: string): number | null {
  if (DIGITS.test(text)) return Number(text)
  const word = text.toLowerCase()
  const exact = NUMBERS.get(word)
  if (exact !== undefined) return exact
  const name = closest(word, NUMBER_NAMES)
  return name === null ? null : NUMBERS.get(name)!
}

/** The number of a quarter or half: a digit or a word such as "third". Marker words such as "q" give null. */
function ordinalOf(text: string, max: number): number | null {
  const word = text.toLowerCase()
  const value = DIGITS.test(word)
    ? Number(word)
    : (ORDINALS.get(word) ?? ORDINALS.get(closest(word, ORDINAL_NAMES) ?? '') ?? null)
  return value !== null && value >= 1 && value <= max ? value : null
}

function unitOf(text: string): Unit | null {
  const first = text.charAt(0).toLowerCase()
  if (first === 'm') return 'month'
  if (first === 'y') return 'year'
  return first === 'q' ? 'quarter' : null
}

interface Relative {
  dir: 'past' | 'future' | 'this' | null
  word: string
  count: number | null
  countAt: number
  unit: Unit | null
  at: number
}

interface Draft {
  at: number
  year: number | null
  span: readonly [number, number] | null
}

/** "past year" and "coming year" roll from the current month; "last year" and "next year" are calendar years. */
function rolls(dir: 'past' | 'future', word: string): boolean {
  return dir === 'past' ? word === 'past' || word.startsWith('t') || word.startsWith('r') : /^[cu]/u.test(word)
}

function nearestUnit(relatives: readonly Relative[], index: number): Unit {
  for (let i = index + 1; i < relatives.length; i++) {
    const unit = relatives[i]!.unit
    if (unit !== null) return unit
  }
  for (let i = index - 1; i >= 0; i--) {
    const unit = relatives[i]!.unit
    if (unit !== null) return unit
  }
  return 'month'
}

const empty = (): Result => ({ past: null, future: null, parts: [], open: null, ytd: false, all: false })

function isEmpty(result: Result): boolean {
  return result.past === null && result.future === null && result.parts.length === 0 && !result.ytd && !result.all
}

const identity = (word: string): string => word

/** `whole` is the typed text when `input` is only its repaired head: a bad date or count after the head still counts. */
export function decode(tags: readonly Tag[], input: string, whole?: string, headLength?: number): Result {
  const tokens = tokenize(input)
  const resumeAt = scanDates(tokens, tags, 0, 1, whole !== undefined)
  if (resumeAt === -1 || uncountable(tokens, identity)) return empty()
  // Exact count words before a unit carry more information than a missing or partial count tag.
  const labels = [...tags]
  for (let at = 1; at < labels.length && at < tokens.length; at++) {
    if (!COUNT_UNIT.test(tokens[at]!.text)) continue
    const word = tokens[at - 1]!.text.toLowerCase()
    if (/^(?:0+|zero)$/u.test(word)) return empty()
    const after = tokens[at + 1]?.text.toLowerCase()
    if (after === 'from' && /^(?:now|today)$/iu.test(tokens[at + 2]?.text ?? '')) {
      labels[at + 1] = 'future'
      labels[at + 2] = 'other'
    }
    // The model saw counts up to 60, so it can miss a longer one after "last" or before "ago".
    const directed = [labels[at - 2], labels[at + 1]].some((tag) => tag === 'past' || tag === 'future')
    if (directed && labels[at - 1] === 'other' && DIGITS.test(word)) labels[at - 1] = 'count'
    const value = NUMBERS.get(word)
    if (value === undefined) continue
    labels[at] = 'unit'
    labels[at - 1] = 'count'
    const hyphen = tokens[at - 2]?.text === '-'
    const tensAt = at - (hyphen ? 3 : 2)
    if (value < 10 && (NUMBERS.get(tokens[tensAt]?.text.toLowerCase() ?? '') ?? 0) >= 20) {
      labels[tensAt] = 'count'
      if (hyphen) labels[at - 2] = 'other'
    }
  }
  wholePeriod(labels, tokens)
  const result = assemble(labels, tokens)
  if (whole === undefined || isEmpty(result)) return result
  const headEnd = headLength ?? headOf(whole).length
  if (headEnd < whole.length && hasBadTail(whole, headEnd, tokens, tags, resumeAt)) return empty()
  return result
}

/** Interpret the supplied tags without correcting them, also used by the word-list baseline. */
export function assemble(labels: readonly Tag[], tokens: ReturnType<typeof tokenize>): Result {
  const relatives: Relative[] = []
  const anchors: { at: number; anchor: Anchor }[] = []
  let draft: Draft | null = null
  let open: Result['open'] = null
  let ytd = false
  let all = false

  const close = () => {
    if (draft !== null) {
      anchors.push({
        at: draft.at,
        anchor: { year: draft.year, from: draft.span?.[0] ?? 1, to: draft.span?.[1] ?? 12 },
      })
    }
    draft = null
  }
  const period = (at: number, span: readonly [number, number]) => {
    if (draft !== null && draft.span === null) draft.span = span
    else {
      close()
      draft = { at, year: null, span }
    }
  }

  for (const [at, tag] of labels.entries()) {
    const text = tokens[at]?.text
    if (text === undefined) break
    const last = relatives.at(-1)
    switch (tag) {
      case 'all':
        all = true
        break
      case 'ytd':
        ytd = true
        break
      case 'past':
      case 'future':
      case 'this':
        close()
        if (last !== undefined && last.dir === null) {
          last.dir = tag
          last.word = text.toLowerCase()
        } else relatives.push({ dir: tag, word: text.toLowerCase(), count: null, countAt: -1, unit: null, at })
        break
      case 'count': {
        const count = numberOf(text)
        if (count === null) break
        const compound =
          last !== undefined &&
          last.unit === null &&
          last.count !== null &&
          last.count >= 20 &&
          last.count % 10 === 0 &&
          count >= 1 &&
          count <= 9 &&
          (last.countAt === at - 1 || (last.countAt === at - 2 && tokens[at - 1]?.text === '-'))
        if (last !== undefined && last.unit === null && last.count === null) last.count = count
        else if (compound) last.count = last.count! + count
        else relatives.push({ dir: null, word: '', count, countAt: at, unit: null, at })
        relatives.at(-1)!.countAt = at
        break
      }
      case 'unit': {
        const unit = unitOf(text)
        if (unit === null) break
        if (last !== undefined && last.unit === null) last.unit = unit
        else relatives.push({ dir: null, word: '', count: null, countAt: -1, unit, at })
        break
      }
      case 'month': {
        const month = monthOf(text)
        if (month !== null) period(at, [month, month])
        break
      }
      case 'quarter': {
        const quarter = ordinalOf(text, 4)
        if (quarter !== null) period(at, [quarter * 3 - 2, quarter * 3])
        break
      }
      case 'half': {
        const half = ordinalOf(text, 2)
        if (half !== null) period(at, [half * 6 - 5, half * 6])
        break
      }
      case 'season': {
        const word = text.toLowerCase()
        const span = SEASONS.get(word) ?? SEASONS.get(closest(word, SEASON_NAMES) ?? '')
        if (span !== undefined) period(at, span)
        break
      }
      case 'year': {
        const year = yearOf(text)
        if (year === null) break
        if (draft !== null && draft.year === null) draft.year = year
        else {
          close()
          draft = { at, year, span: null }
        }
        break
      }
      case 'since':
        close()
        open ??= 'since'
        break
      case 'sep':
      case 'until':
        // A connective before anything else, as in "to jun 2026", leaves the start open; after a part it joins two.
        if (draft === null && anchors.length === 0 && relatives.length === 0) open ??= 'until'
        close()
        break
      case 'other':
        break
    }
  }
  close()

  let past: number | null = null
  let future: number | null = null
  for (const [index, relative] of relatives.entries()) {
    const unit = relative.unit ?? nearestUnit(relatives, index)
    const months = UNIT_MONTHS[unit]
    if (relative.dir === 'this') {
      anchors.push({ at: relative.at, anchor: { unit: relative.unit ?? 'month', offset: 0 } })
    } else if (relative.count !== null) {
      if (relative.count > 0) {
        if (relative.dir === 'future') future = relative.count * months
        else past = relative.count * months
      }
    } else if (relative.dir !== null && relative.unit !== null) {
      if (rolls(relative.dir, relative.word)) {
        if (relative.dir === 'future') future = months
        else past = months
      } else anchors.push({ at: relative.at, anchor: { unit, offset: relative.dir === 'future' ? 1 : -1 } })
    }
  }

  let parts: readonly Anchor[]
  if (anchors.length === 0) parts = []
  else if (anchors.length === 1) parts = [anchors[0]!.anchor]
  else {
    const ordered = anchors.toSorted((a, b) => a.at - b.at)
    parts = [ordered[0]!.anchor, ordered.at(-1)!.anchor]
  }
  return { past, future, parts, open: parts.length === 1 ? open : null, ytd, all }
}
