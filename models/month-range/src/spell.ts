// Spelling repair before the model reads the text. The model sees a token as hashed rows of its whole spelling, so a
// typo is a word it has never seen; this step turns "septmber" back into "september". The generators run it on every
// row, so the data holds what the model reads at run time.
import { tokenize } from 'gpu-engine'

/** The words that carry meaning in a month range and should be repaired or kept intact. Shorter words are left as typed. */
export const WORDS: readonly string[] = (
  'january february march april august september october november december ' +
  'spring summer autumn winter months month years year quarters quarter ' +
  'three seven eight eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety ' +
  'first second third fourth ' +
  'previous prior trailing rolling coming upcoming following current ahead forward ' +
  'since until through starting beginning ending between onwards onward today present ' +
  'history everything entire whole available complete range'
).split(' ')

const WORD_SET: ReadonlySet<string> = new Set(WORDS)
const BY_FIRST: ReadonlyMap<string, readonly string[]> = (() => {
  const map = new Map<string, string[]>()
  for (const word of WORDS) {
    const key = word.charAt(0)
    const bucket = map.get(key)
    if (bucket === undefined) map.set(key, [word])
    else bucket.push(word)
  }
  return map
})()

// Reusable DP rows for Damerau-Levenshtein so spelling repair allocates nothing in the hot path.
let dpPrevPrev = new Uint8Array(32)
let dpPrev = new Uint8Array(32)
let dpCurr = new Uint8Array(32)

/** Edits between two words, where swapping two neighbouring letters counts as one. Stops early past `limit`. */
function distance(a: string, b: string, limit: number): number {
  const m = a.length
  const n = b.length
  if (Math.abs(m - n) > limit) return limit + 1
  const needed = n + 1
  if (dpCurr.length < needed) {
    dpPrevPrev = new Uint8Array(needed)
    dpPrev = new Uint8Array(needed)
    dpCurr = new Uint8Array(needed)
  }
  for (let j = 0; j <= n; j++) dpPrev[j] = j
  let prevMin = 0
  for (let i = 1; i <= m; i++) {
    dpCurr[0] = i
    let rowMin = i
    const ai = a.charCodeAt(i - 1)
    const aiPrev = i > 1 ? a.charCodeAt(i - 2) : -1
    for (let j = 1; j <= n; j++) {
      const bj = b.charCodeAt(j - 1)
      let best = dpPrev[j]! + 1
      const ins = dpCurr[j - 1]! + 1
      if (ins < best) best = ins
      const sub = dpPrev[j - 1]! + (ai === bj ? 0 : 1)
      if (sub < best) best = sub
      if (i > 1 && j > 1 && ai === b.charCodeAt(j - 2) && aiPrev === bj) {
        const trans = dpPrevPrev[j - 2]! + 1
        if (trans < best) best = trans
      }
      dpCurr[j] = best
      if (best < rowMin) rowMin = best
    }
    if (rowMin > limit && prevMin > limit) return limit + 1
    prevMin = rowMin
    const tmp = dpPrevPrev
    dpPrevPrev = dpPrev
    dpPrev = dpCurr
    dpCurr = tmp
  }
  return dpPrev[n]!
}

function sameLead(word: string, name: string): boolean {
  const w0 = word.charCodeAt(0)
  const n0 = name.charCodeAt(0)
  return w0 === n0 || (w0 === name.charCodeAt(1) && word.charCodeAt(1) === n0)
}

function isPluralPair(a: string, b: string): boolean {
  return `${a}s` === b || `${b}s` === a
}

interface MatchState {
  best: string | null
  bestDistance: number
  tie: boolean
}

function scanList(
  word: string,
  candidates: readonly string[],
  limit: number,
  state: MatchState,
  transposedOnly: boolean,
): void {
  for (const name of candidates) {
    if (name.length < 5) continue
    if (transposedOnly ? word.charCodeAt(0) !== name.charCodeAt(1) : !sameLead(word, name)) continue
    const d = distance(word, name, limit)
    if (d > limit) continue
    if (d < state.bestDistance) {
      state.best = name
      state.bestDistance = d
      state.tie = false
    } else if (d === state.bestDistance && state.best !== null) {
      if (isPluralPair(state.best, name)) {
        const bestDiff = Math.abs(state.best.length - word.length)
        const nameDiff = Math.abs(name.length - word.length)
        if (nameDiff < bestDiff || (nameDiff === bestDiff && name.length > state.best.length)) state.best = name
      } else {
        state.tie = true
      }
    }
  }
}

/** The one name `word` is, or is a typo of: an exact match, else the only closest name within one edit (two for long words). */
export function closest(word: string, names: readonly string[]): string | null {
  const exact = names === WORDS ? WORD_SET.has(word) : names.includes(word)
  if (exact) return word
  if (word.length < 4) return null
  const limit = word.length >= 7 ? 2 : 1
  const state: MatchState = { best: null, bestDistance: limit + 1, tie: false }
  if (names === WORDS) {
    const first = BY_FIRST.get(word.charAt(0))
    if (first !== undefined) scanList(word, first, limit, state, false)
    if (word.length >= 2 && word.charAt(1) !== word.charAt(0)) {
      const second = BY_FIRST.get(word.charAt(1))
      if (second !== undefined) scanList(word, second, limit, state, true)
    }
  } else {
    scanList(word, names, limit, state, false)
  }
  return state.tie ? null : state.best
}

const LETTERS_4 = /^\p{L}{4,}$/u

/** `text` with each misspelt word of `WORDS` repaired, in the case it was typed in. Every token keeps its place. */
export function correct(text: string): string {
  let out = ''
  let end = 0
  let changed = false
  for (const token of tokenize(text)) {
    const raw = token.text
    if (raw.length >= 4) {
      const word = raw.toLowerCase()
      const fixed = LETTERS_4.test(word) ? closest(word, WORDS) : null
      if (fixed !== null && fixed !== word) {
        if (!changed) {
          out = text.slice(0, token.start)
          changed = true
        } else {
          out += text.slice(end, token.start)
        }
        if (raw === raw.toUpperCase()) out += fixed.toUpperCase()
        else if (raw.charAt(0) !== word.charAt(0)) out += fixed.charAt(0).toUpperCase() + fixed.slice(1)
        else out += fixed
        end = token.end
      }
    }
  }
  return changed ? out + text.slice(end) : text
}
