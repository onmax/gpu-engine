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
      const forms = [
        word,
        word.toUpperCase(),
        word.charAt(0).toUpperCase() + word.slice(1),
        word.replace(/s$/u, 'ſ'),
        word.replace(/k/u, '\u212a'),
      ]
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

  it('reads and repairs only the head and local suspect windows of a long text', async () => {
    const lower = vi.spyOn(String.prototype, 'toLowerCase')
    try {
      const work = async (text: string) => {
        tokenized.length = 0
        lower.mockClear()
        const result = await run(text)
        return {
          result,
          characters: tokenized.reduce((sum, length) => sum + length, 0),
          words: lower.mock.calls.length,
        }
      }
      const short = await work(HEAD + 'septmber previuos '.repeat(20))
      expect(short.characters).toBeGreaterThan(0)
      expect(short.words).toBeGreaterThan(0)
      expect(await work(HEAD + 'septmber previuos '.repeat(5000))).toEqual(short)

      // A numeric date inside the head never triggers tail tokenization on clean prose.
      const numericHead = `01/2026 to 06/2026 ${'report '.repeat(22)}`
      const numericShort = await work(numericHead + 'septmber previuos '.repeat(20))
      expect(await work(numericHead + 'septmber previuos '.repeat(5000))).toEqual(numericShort)

      // A harmless day word in the tail checks only its preceding word without tokenizing the tail.
      const everyDay = `${HEAD}${'septmber previuos '.repeat(5000)}every day`
      const everyDayWork = await work(everyDay)
      expect(everyDayWork.result.parts).toHaveLength(2)
      expect(everyDayWork.characters).toBe(short.characters)

      // A date further on tokenizes only its local numeric window, and still repairs only the head.
      const dated = `${HEAD}${'septmber previuos '.repeat(5000)}2026-12 `
      const datedWork = await work(dated)
      expect(datedWork.result.parts).toHaveLength(2)
      expect(datedWork.characters).toBe(short.characters + '2026-12'.length)
      expect(datedWork.words).toBe(short.words)

      // An invalid date or day count in the tail invalidates the range with only local work.
      const badDate = `${HEAD}${'septmber previuos '.repeat(5000)}13/2026 `
      const badDateWork = await work(badDate)
      expect(badDateWork.result.parts).toHaveLength(0)
      expect(badDateWork.characters).toBe(short.characters + '13/2026'.length)

      const badDays = `${HEAD}${'septmber previuos '.repeat(5000)}90 days`
      const badDaysWork = await work(badDays)
      expect(badDaysWork.result.parts).toHaveLength(0)
      expect(badDaysWork.characters).toBe(short.characters)
    } finally {
      lower.mockRestore()
    }
  })

  it('matches the plain path on 500K texts with numeric heads and tail patterns', async () => {
    const prose = 'report customer revenue growth summary '.repeat(12_820)
    const numericHead = `01/2026 to 06/2026 ${'report '.repeat(22)}`
    const none = { past: null, future: null, parts: [], open: null, ytd: false, all: false }

    const validNumeric = await run(`${numericHead}${prose}`)
    expect(validNumeric.parts).toHaveLength(2)
    expect(validNumeric).toEqual(await plain(`${numericHead}report`))

    const validEveryDay = await run(`${HEAD}${prose}every day`)
    expect(validEveryDay.parts).toHaveLength(2)

    const validDate = await run(`${HEAD}${prose}2026-12`)
    expect(validDate.parts).toHaveLength(2)

    expect(await run(`${HEAD}${prose}13/2026`)).toEqual(none)
    expect(await run(`${HEAD}${prose}90 days`)).toEqual(none)
  })

  it('matches the plain path on boundary-straddling, chained, and Unicode edge cases', async () => {
    const cases: string[] = [
      // Boundary-straddling dates, decimals, apostrophes, tags-aware dashes, and huge whitespace gaps across tokens 18..30.
      ...Array.from({ length: 13 }, (_, offset) => offset + 18).flatMap((pad) => [
        `jan 2026 ${'report '.repeat(pad)}13/2026 report`,
        `jan 2026 ${'report '.repeat(pad)}13 / 2026 report`,
        `jan 2026 ${'report '.repeat(pad)}13/'26 report`,
        `jan 2026 ${'report '.repeat(pad)}Jan '26 - '27 report`,
        `jan 2026 ${'report '.repeat(pad)}Jan 26 - 06/27 report`,
        `jan 2026 ${'report '.repeat(pad)}Jan 26 - 13/27 report`,
        `jan 2026 ${'report '.repeat(pad)}2026-01-00 report`,
        `jan 2026 ${'report '.repeat(pad)}2026-01-13/2026 report`,
        `jan 2026 ${'report '.repeat(pad)}2026-01.5 years report`,
        `jan 2026 ${'report '.repeat(pad)}2026-01.5${' '.repeat(500)}years`,
        `jan 2026 ${'report '.repeat(pad)}1/0/2026 report`,
        `jan 2026 ${'report '.repeat(pad)}1/2.5 years report`,
        `jan 2026 ${'report '.repeat(pad)}1.5${' '.repeat(500)}monts`,
        `jan 2026 ${'report '.repeat(pad)}two${' '.repeat(500)}days`,
        `jan 2026 ${'report '.repeat(pad)}ninty${' '.repeat(500)}w\u212a\u017f`,
      ]),
      // Chained dates, Unicode whitespace, BOM, Kelvin sign, long s, Arabic-Indic digits, combining marks, lone surrogates.
      `${HEAD}01/26-06/27-13/28`,
      `${HEAD}01/26-06/27-00/28`,
      `${HEAD}01/26/00`,
      `${HEAD}1/2-3/4-5/2026`,
      `${HEAD}1/2-3/4-13/2026`,
      `${HEAD}13\ufeff/2026`,
      `${HEAD}13/\ufeff2026`,
      `${HEAD}13\ufeff/00/2026`,
      `${HEAD}13\u0301/2026`,
      `${HEAD}13/\u03012026`,
      `${HEAD}13/'\u03012026`,
      `${HEAD}13/2026\u0301`,
      `${HEAD}13/2026\u0663`,
      `${HEAD}\u066313/2026`,
      `${HEAD}2026\u03012026 days`,
      `${HEAD}2025\u{e0100}26 weeks`,
      `${HEAD}\u0663\u030190 days`,
      `${HEAD}a\u030190 days`,
      `${HEAD}123${'\u0301'.repeat(35)}five days`,
      `${HEAD}${'\u00e9'.repeat(60)}90 days`,
      `${HEAD}${'\u00e9'.repeat(60)} days`,
      `${HEAD}fiv\u00e9 days`,
      `${HEAD}five\u0301 days`,
      `${HEAD}90w\u212a`,
      `${HEAD}90wee\u212a\u017f`,
      `${HEAD}1.5 ye\u00e1rs`,
      `${HEAD}1.5 year\u017f`,
      `${HEAD}1.5 years\u0301`,
      `${HEAD}1.5\u0301 years`,
      `${HEAD}1.5👍1.5 years`,
      `${HEAD}1.5\u0085\u00a0\u3000years`,
      `${HEAD}13\u0085/\u00a0'\u30002026`,
      `${HEAD}90days\u{e0100}`,
      `${HEAD}x\u0301days`,
      `${HEAD}90 \ud83ddays`,
      `${HEAD}01/26-\u066313/2026`,
      `${HEAD}1.5, 6 years`,
      `${HEAD}1.5,6 years`,
      `${HEAD}1.5/2026 days`,
    ]
    for (const text of cases) {
      const expected = await plain(text)
      const actual = await run(text)
      if (JSON.stringify(actual) !== JSON.stringify(expected)) expect(actual, JSON.stringify(text)).toEqual(expected)
    }
    // Direct 3-argument decode() without headLength matches shipped run().
    const sample = `${HEAD}report 13/2026`
    const head = headOf(sample)
    const repaired = correct(head)
    const [error, tags] = await model.run(repaired)
    if (error) throw new Error(error.message)
    expect(decode(tags, repaired, sample)).toEqual(await plain(sample))
  })

  it('answers like the plain path on 5,000 randomized long texts cut at the head', async () => {
    const next = random(20261226)
    const pick = (items: readonly string[]) => items[Math.floor(next() * items.length)]!
    const heads = ['jan 2026 to septmber 2026 ', '01/2026 to 06/2026 ', 'last 6 months ', "Jan '26 - 06/27 ", 'report ']
    const pool = [
      'jan',
      '2026',
      '26',
      '27',
      '01',
      '06',
      '12',
      '13',
      '00',
      '0',
      '1',
      '2',
      '5',
      '90',
      '/',
      '-',
      '.',
      ',',
      "'",
      ' ',
      '  ',
      '\u0085',
      '\u00a0',
      '\ufeff',
      '\n',
      'days',
      'day',
      'week',
      'weeks',
      'wk',
      'wks',
      'day\u017f',
      'w\u212a',
      'wee\u212a\u017f',
      'years',
      'monts',
      'm',
      'y',
      'year\u017f',
      'ye\u00e1rs',
      'two',
      'five',
      'ninty',
      'fiv\u00e9',
      'zero',
      'report',
      'every',
      'weekday',
      '\u0301',
      '\u{e0100}',
      '\u0663',
      '\ud83d',
      '👍',
      '一月',
    ]
    let cutCount = 0
    for (let round = 0; round < 5000; round++) {
      let text = pick(heads)
      const pad = 20 + Math.floor(next() * 12)
      for (let i = 0; i < pad; i++) text += next() < 0.75 ? 'report ' : `${pick(pool)}${next() < 0.6 ? ' ' : ''}`
      const tailTokens = 8 + Math.floor(next() * 24)
      for (let i = 0; i < tailTokens; i++) text += pick(pool)
      if (headOf(text) === text) text += ' report'.repeat(40)
      expect(headOf(text)).not.toBe(text)
      cutCount++
      const expected = await plain(text)
      const actual = await run(text)
      if (JSON.stringify(actual) !== JSON.stringify(expected)) expect(actual, JSON.stringify(text)).toEqual(expected)
    }
    expect(cutCount).toBe(5000)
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
