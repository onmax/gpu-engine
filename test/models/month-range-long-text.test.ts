// models/month-range on text longer than the model reads: the answer is the one of the plain path, which repairs and
// tokenizes the whole text, and the work stops at the head unless the rest can hold a bad date or count.

import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { loadModel, tokenize } from '../../src/index.ts'
import definition from '../../models/month-range/month-range.model.ts'
import { decode, HEAD_TOKENS, headOf, SUSPECT } from '../../models/month-range/src/decode.ts'
import { load } from '../../models/month-range/src/index.ts'
import type { Loaded } from '../../models/month-range/src/index.ts'
import { correct, repair, WORDS } from '../../models/month-range/src/spell.ts'
import { weightsHex } from '../../models/month-range/src/weights.ts'

const tokenized = vi.hoisted((): number[] => [])
vi.mock('gpu-engine', async (original) => {
  const library = await original<typeof import('../../src/index.ts')>()
  return {
    ...library,
    tokenize(text: string) {
      tokenized.push(text.length)
      return library.tokenize(text)
    },
  }
})

const DAY_WORDS = ['day', 'days', 'week', 'weeks', 'wk', 'wks']
/** Text the model answers with a range, 27 tokens long with the words after it. */
const HEAD = `jan 2026 to septmber 2026 ${'report '.repeat(22)}`

let shipped: Loaded
let model: Awaited<ReturnType<typeof loadModel<typeof definition>>>

beforeAll(async () => {
  shipped = await load({ backend: 'cpu' })
  model = await loadModel<typeof definition>(new Uint8Array(Buffer.from(weightsHex, 'hex')), { backend: 'cpu' })
})

afterAll(async () => {
  await shipped.destroy()
  await model.destroy()
})

beforeEach(() => {
  tokenized.length = 0
})

/** The plain path: repair the whole text, run the model on it and decode the whole of it. */
async function plain(text: string) {
  const repaired = correct(text)
  const [error, tags] = await model.run(repaired)
  if (error) throw new Error(error.message)
  return decode(tags, repaired)
}

async function run(text: string) {
  const [error, result] = await shipped.run(text)
  if (error) throw new Error(error.message)
  return result
}

function random(seed: number): () => number {
  let state = seed
  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), state | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
  }
}

const RANGE_WORDS =
  'jan septmber SEPTMBER Febuary 2026 26 13 06 0 zero last next previuos twelve fourty twenty five years monts quartr months m y ago from now today since until q3 h1 ytd all full year to'
const TEXT_WORDS = `the revenue report customer few birthdays weekday dayſ é́ 一月 日本語 👍 \u{e0100} \ud83d ٣ ' \ufeff \u0085 \n x\u0301`
const BAD_WORDS = "/ - . , ' 1.5 1,5 2,000 13/2026 2026-13 01/02-03 90 ninty days day weeks WKS wk 12 40"

describe('gpu-engine/month-range on long text', () => {
  it('answers like the plain path on generated texts', async () => {
    const next = random(20261225)
    const pick = (words: readonly string[]) => words[Math.floor(next() * words.length)]!
    const calm = `${RANGE_WORDS} ${TEXT_WORDS}`.split(' ')
    const bad = BAD_WORDS.split(' ')
    const seen = { cut: 0, cutWithRange: 0, badAfterHead: 0 }
    for (let round = 0; round < 6000; round++) {
      // Few kinds of words in most texts, so the model finds ranges; bad words from a random place on, or nowhere.
      const words = calm.filter(() => next() < 0.3)
      if (words.length === 0) continue
      const count = 18 + Math.floor(next() * 80)
      const badFrom = next() < 0.5 ? Infinity : Math.floor(next() * count)
      const gap = next() < 0.5 ? 0 : 10
      let text = ''
      for (let i = 0; i < count; i++) {
        text += i >= badFrom && next() < 0.3 ? pick(bad) : pick(words)
        text += next() < 0.8 ? ' ' : ' '.repeat(Math.floor(next() * gap))
      }
      const expected = await plain(text)
      const actual = await run(text)
      if (JSON.stringify(actual) !== JSON.stringify(expected)) expect(actual, JSON.stringify(text)).toEqual(expected)
      const head = headOf(text)
      if (head === text) continue
      seen.cut++
      const empty = expected.past === null && expected.future === null && expected.parts.length === 0
      if (!empty) seen.cutWithRange++
      else if ((await plain(head)).parts.length > 0) seen.badAfterHead++
    }
    // The three cases that matter all came up.
    expect(seen.cut).toBeGreaterThan(1000)
    expect(seen.cutWithRange).toBeGreaterThan(200)
    expect(seen.badAfterHead).toBeGreaterThan(50)
  })

  it.each(['septmber', 'SEPTMBER', 'monts', 'fourty', 'zero', '2026', '一月', '👍', 'x\u0301'])(
    'answers like the plain path with %s at tokens 18 to 32',
    async (word) => {
      for (let at = 18; at <= 32; at++) {
        for (const rest of ['jan 2026 ', 'from now ', 'months ago ']) {
          const text = `${'report '.repeat(at)}${word} ${rest}${'customers '.repeat(30)}`
          expect(headOf(text)).not.toBe(text)
          expect(await run(text)).toEqual(await plain(text))
        }
      }
    },
  )

  it.each([
    '13/2026',
    '13 / 2026',
    "13-'26",
    '13\u0085.\u00a02026',
    '2026-00',
    '1.5 years',
    '2,5 monts',
    '90 days',
    'ninty weeks',
    'NINTY WKS',
    'two\ndays',
  ])('gives no range for %j anywhere after the head', async (bad) => {
    const none = { past: null, future: null, parts: [], open: null, ytd: false, all: false }
    expect((await run(HEAD + 'report '.repeat(400))).parts).toHaveLength(2)
    for (const before of [0, 1, 2, 50, 600]) {
      const text = `${HEAD}${'report '.repeat(before)}${bad} ${'report '.repeat(40)}`
      expect(await plain(text)).toEqual(none)
      expect(await run(text)).toEqual(none)
      expect(await run(text.trimEnd().slice(0, text.lastIndexOf(bad) + bad.length))).toEqual(none)
    }
  })

  it('keeps the whole of each token in the head wherever the scanned part ends', () => {
    // A variation selector is a mark in two UTF-16 units: half of it alone would be a token of its own.
    for (const tail of ['a\u{e0100}b', '\u{20000}\u{20001}', 'septmber', '👍👍', '\u0301\u0301', '12345', '   ']) {
      for (let pad = 0; pad < 40; pad++) {
        const text = `${' '.repeat(170 + pad)}${'ab '.repeat(25)}${tail}${tail} ${'word '.repeat(900)}`
        const head = headOf(text)
        expect(head).not.toBe(text)
        expect(tokenize(head)).toEqual(tokenize(text).slice(0, HEAD_TOKENS))
      }
    }
  })

  it('holds the facts the head and the scan rely on', () => {
    expect(HEAD_TOKENS).toBe(definition.input.max + 2)
    // Every space of the tokenizer may stand between the parts of a date.
    let spaces = 0
    for (let point = 0; point <= 0x10ffff; point++) {
      const space = String.fromCodePoint(point)
      if (tokenize(space).length > 0) continue
      spaces++
      expect(SUSPECT.test(`1${space}/${space}'${space}2`), point.toString(16)).toBe(true)
    }
    expect(spaces).toBeGreaterThan(20)
    // The repair neither changes a day or week word nor makes one.
    for (const word of DAY_WORDS) {
      expect(WORDS).not.toContain(word)
      const forms = [word, word.toUpperCase(), word.charAt(0).toUpperCase() + word.slice(1), word.replace(/s$/u, 'ſ')]
      for (const form of forms) {
        expect(repair(form)).toBe(form)
        for (const text of [form, `90${form}`, `90 ${form}.`, `_${form}`]) expect(SUSPECT.test(text), text).toBe(true)
      }
    }
    // The repair changes words in place: the text keeps its tokens and the gaps between them.
    const text = 'the septmber,SEPTMBER 12monts x\u0301 previuos-quartr Esptember一月 fourty👍fivve'
    const typed = tokenize(text)
    const repaired = tokenize(correct(text))
    expect(repaired.map((token) => token.text)).toEqual(typed.map((token) => repair(token.text)))
    const gaps = (tokens: typeof typed) => tokens.map((token, at) => token.start - (tokens[at - 1]?.end ?? 0))
    expect(gaps(repaired)).toEqual(gaps(typed))
  })

  it('reads and repairs only the head of a long text', async () => {
    const lower = vi.spyOn(String.prototype, 'toLowerCase')
    try {
      const work = async (text: string) => {
        tokenized.length = 0
        lower.mockClear()
        await run(text)
        return { characters: tokenized.reduce((sum, length) => sum + length, 0), words: lower.mock.calls.length }
      }
      const short = await work(HEAD + 'septmber previuos '.repeat(20))
      expect(short.characters).toBeGreaterThan(0)
      expect(short.words).toBeGreaterThan(0)
      expect(await work(HEAD + 'septmber previuos '.repeat(5000))).toEqual(short)
      // A date further on makes it read the whole text once more, and still repair only the head.
      const dated = `${HEAD}${'septmber previuos '.repeat(5000)}2026-12 `
      expect(await work(dated)).toEqual({ characters: short.characters + dated.length, words: short.words })
    } finally {
      lower.mockRestore()
    }
  })

  it.each([
    ['spaces', ' '],
    ['a digit, then spaces', `1${' '.repeat(100_000)}`],
    ['digits', '1'],
    ['digits and spaces', '1 '],
    ['separators', '/'],
    ['digits before separators and apostrophes', "1 / ' "],
    ['one word', 'a'],
    ['day words', 'days '],
    ['joined day words', 'days'],
    ['dates', '01/02-'],
    ['CJK', '一月'],
    ['emoji', '👍'],
    ['half surrogate pairs', '\ud83d'],
  ])('answers like the plain path on 100,000 characters of %s', async (_, part) => {
    const text = part.repeat(Math.ceil(100_000 / part.length))
    for (const long of [text, `${HEAD}${text}`, `${text} jan 2026`]) expect(await run(long)).toEqual(await plain(long))
  })
})
