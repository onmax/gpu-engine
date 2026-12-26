import { describe, expect, it, vi } from 'vite-plus/test'
import { features as f } from '../../src/define.ts'
import { GpuEngineError } from '../../src/errors.ts'
import { featurize, lengthBucket, rowLayout, SHAPE_CLASS, shapeClass, tokenCount } from '../../src/kit/featurize.ts'
import {
  FNV_BASIS,
  fnv1aBytes,
  fnv1aUtf8String,
  fnvBasis,
  tryFastHashRange,
  tryWriteHashTwoRange,
} from '../../src/kit/hash.ts'
import { countTokens, tokenize } from '../../src/kit/tokenize.ts'
import type { ModelInput, TokensInput } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'

// Invisible code points, spelled out so no editor or formatter can normalise them away.
const ACUTE = String.fromCodePoint(0x301)
const EMOJI_STYLE = String.fromCodePoint(0xfe0f)
const LONE_HIGH = String.fromCharCode(0xd800)
const LONE_LOW = String.fromCharCode(0xdc00)

const input = f.tokens({ max: 8, rows: [f.shape(), f.hash({ buckets: 64, k: 2 }), f.flag({ name: 'unit' })] })

/** Rows per token, so a failure shows which token moved. */
const byToken = (value: ModelInput, definition: TokensInput = input) => {
  const { count, slots, rows } = featurize(definition, value)
  return Array.from({ length: count }, (_, t) => Array.from(rows.subarray(t * slots, (t + 1) * slots)))
}

/** SPEC.md section 5 written out over `tokenize`, every token first and the cut last, to check `featurize` against. */
const expectedRows = (definition: TokensInput, text: string, flags: Record<string, boolean[]> = {}) => {
  const { blocks, slots } = rowLayout(definition)
  const rows = tokenize(text).map((token, t) => {
    const row = Array.from({ length: slots }, () => -1)
    const key = new TextEncoder().encode(token.text.toLowerCase().normalize('NFC'))
    for (const { feature, row: base, slot } of blocks) {
      if (feature.kind === 'shape') {
        row[slot] = base + shapeClass(token.text)
        row[slot + 1] = base + 8 + lengthBucket(token.text)
      } else if (feature.kind === 'flag') {
        if (Object.hasOwn(flags, feature.name) && flags[feature.name]?.[t] === true) row[slot] = base
      } else {
        const taken = new Set<number>()
        for (let j = 0; j < feature.k; j++) {
          let bucket = fnv1aBytes(key, fnvBasis(j)) % feature.buckets
          while (taken.has(bucket)) bucket = (bucket + 1) % feature.buckets
          taken.add(bucket)
          row[slot + j] = base + bucket
        }
      }
    }
    return row
  })
  const kept = rows.slice(0, definition.max)
  return { count: kept.length, slots, rows: Int32Array.from(kept.flat()) }
}

const letter = (n: number) => String.fromCodePoint(97 + (n % 26))

const thrown = (run: () => unknown) => {
  try {
    run()
  } catch (error) {
    if (error instanceof GpuEngineError) return error
    throw error
  }
  throw new Error('expected a GpuEngineError')
}

describe('rowLayout', () => {
  it('places each row in its own block of slots and embedding rows, in list order', () => {
    expect(rowLayout(input)).toEqual({
      slots: 5,
      rows: 78,
      blocks: [
        { feature: { kind: 'shape' }, row: 0, rows: 13, slot: 0, slots: 2 },
        { feature: { kind: 'hash', buckets: 64, k: 2 }, row: 13, rows: 64, slot: 2, slots: 2 },
        { feature: { kind: 'flag', name: 'unit' }, row: 77, rows: 1, slot: 4, slots: 1 },
      ],
    })
  })

  it.each<[string, TokensInput, string]>([
    ['max is zero', { kind: 'tokens', max: 0, rows: [f.shape()] }, 'max is 0'],
    ['max is fractional', { kind: 'tokens', max: 1.5, rows: [f.shape()] }, 'max is 1.5'],
    ['rows is empty', { kind: 'tokens', max: 4, rows: [] }, 'rows is empty'],
    ['buckets is zero', f.tokens({ max: 4, rows: [f.hash({ buckets: 0, k: 1 })] }), 'rows[0].buckets'],
    ['k is zero', f.tokens({ max: 4, rows: [f.hash({ buckets: 8, k: 0 })] }), 'rows[0].k is 0'],
    ['k exceeds buckets', f.tokens({ max: 4, rows: [f.hash({ buckets: 2, k: 3 })] }), 'from 1 to 2'],
    ['k is fractional', f.tokens({ max: 4, rows: [f.hash({ buckets: 8, k: 1.5 })] }), 'rows[0].k is 1.5'],
    ['a flag name is empty', f.tokens({ max: 4, rows: [f.flag({ name: '' })] }), 'empty flag name'],
    ['two shape rows', f.tokens({ max: 4, rows: [f.shape(), f.shape()] }), 'more than one shape row'],
    ['a repeated flag', f.tokens({ max: 4, rows: [f.flag({ name: 'x' }), f.flag({ name: 'x' })] }), "flag 'x' twice"],
  ])('throws DEFINE_FEATURE_ROW when %s', (_, definition, message) => {
    const error = thrown(() => rowLayout(definition))
    expect(error.code).toBe('DEFINE_FEATURE_ROW')
    expect(error.message).toContain(message)
    expect(error.diagnostic.fix).toContain('features.tokens')
  })

  it('throws DEFINE_FEATURE_ROW for a row kind it does not know, such as one read from a weights file', () => {
    const definition = { kind: 'tokens', max: 4, rows: [{ kind: 'prefix' }] }
    const error = thrown(() => Reflect.apply(rowLayout, undefined, [definition]))
    expect(error.code).toBe('DEFINE_FEATURE_ROW')
    expect(error.message).toContain("rows[0] has the unknown kind 'prefix'")
  })
})

describe('featurize golden rows', () => {
  // These rows are the contract between the trainer and every runtime. Changing one is a format change.
  it('is fixed for a plain input', () => {
    expect(byToken('Convert 12 kg to pounds')).toEqual([
      [2, 11, 69, 26, -1],
      [5, 9, 55, 74, -1],
      [0, 9, 68, 69, -1],
      [0, 9, 49, 16, -1],
      [0, 11, 31, 42, -1],
    ])
  })

  it('is fixed for an input with flags and punctuation', () => {
    const unit = [false, false, true, false, false, true, false]
    expect(byToken({ text: 'how many feet in 3 miles?', flags: { unit } })).toEqual([
      [0, 10, 26, 13, -1],
      [0, 10, 47, 46, -1],
      [0, 10, 34, 51, 77],
      [0, 9, 43, 14, -1],
      [5, 8, 15, 68, -1],
      [0, 11, 46, 13, 77],
      [6, 8, 27, 32, -1],
    ])
  })

  it('is fixed for Unicode input', () => {
    expect(byToken('Ünïcode ÉCOLE 東京')).toEqual([
      [2, 11, 56, 43, -1],
      [1, 11, 13, 44, -1],
      [4, 9, 60, 49, -1],
    ])
  })
})

describe('featurize', () => {
  it('returns count, slots and an Int32Array of count * slots', () => {
    const result = featurize(input, 'one two')
    expect(result.count).toBe(2)
    expect(result.slots).toBe(5)
    expect(result.rows).toBeInstanceOf(Int32Array)
    expect(result.rows.length).toBe(10)
    expect(featurize(input, '')).toEqual({ count: 0, slots: 5, rows: new Int32Array(0) })
  })

  it('truncates to max tokens and keeps the rows of the tokens it keeps', () => {
    const text = 'a b c d e f g h i j k l'
    const wide = f.tokens({ ...input, max: 20 })
    expect(featurize(input, text).count).toBe(8)
    expect(byToken(text)).toEqual(byToken(text, wide).slice(0, 8))
    expect(featurize(input, 'a b c d e f g h').count).toBe(8)
    expect(featurize(f.tokens({ ...input, max: 1 }), 'only first').count).toBe(1)
  })

  it('switches a flag row on only where the flag is true, and leaves -1 elsewhere', () => {
    const rows = byToken({ text: 'x y z', flags: { unit: [true, false, true] } })
    expect(rows.map((token) => token[4])).toEqual([77, -1, 77])
  })

  it('treats a string input and a missing declared flag as off', () => {
    expect(byToken('x y').map((token) => token[4])).toEqual([-1, -1])
    expect(byToken({ text: 'x y', flags: {} })).toEqual(byToken('x y'))
    expect(byToken({ text: 'x y' })).toEqual(byToken('x y'))
  })

  it('reads only flags the input owns, so a flag named like an Object member stays off', () => {
    const named = f.tokens({ max: 4, rows: [f.flag({ name: 'constructor' }), f.flag({ name: 'toString' })] })
    expect(byToken('x y', named)).toEqual([
      [-1, -1],
      [-1, -1],
    ])
    expect(byToken({ text: 'x y', flags: { toString: [false, true] } }, named)).toEqual([
      [-1, -1],
      [-1, 1],
    ])
  })

  it('validates non-enumerable flag lists before reading them', () => {
    const flags = Object.defineProperty({}, 'unit', { value: [true] })
    expect(byToken({ text: 'one', flags })[0]?.[4]).toBe(77)
    const error = thrown(() => featurize(input, { text: 'one two', flags }))
    expect(error.message).toBe("RUN_INPUT_INVALID: flag 'unit' has 1 entries, expected 2 booleans, one per token")
  })

  it('counts flags per token before truncation', () => {
    const narrow = f.tokens({ ...input, max: 2 })
    const unit = [false, true, true, true]
    expect(byToken({ text: 'a b c d', flags: { unit } }, narrow).map((token) => token[4])).toEqual([-1, 77])
    const error = thrown(() => featurize(narrow, { text: 'a b c d', flags: { unit: [false, true] } }))
    expect(error.message).toBe("RUN_INPUT_INVALID: flag 'unit' has 2 entries, expected 4 booleans, one per token")
  })

  it('rejects a flag list with a hole, before or after the cut at max', () => {
    const narrow = f.tokens({ ...input, max: 1 })
    for (const hole of [1, 0]) {
      const unit: boolean[] = []
      unit[1 - hole] = true
      unit.length = 2
      const error = thrown(() => featurize(narrow, { text: 'one two', flags: { unit } }))
      expect(error.message).toBe("RUN_INPUT_INVALID: flag 'unit' has 2 entries, expected 2 booleans, one per token")
    }
    expect(byToken({ text: 'one two', flags: { unit: [true, false] } }, narrow).map((token) => token[4])).toEqual([77])
  })

  it.each<[string, unknown, string]>([
    ['a flag list is too short', { text: 'secret words', flags: { unit: [true] } }, '1 entries, expected 2'],
    ['a flag is not declared', { text: 'secret words', flags: { metric: [true, true] } }, "'metric'"],
    ['a flag value is not a boolean', { text: 'secret words', flags: { unit: [1, 0] } }, 'expected 2 booleans'],
    ['a flag is not a list', { text: 'secret words', flags: { unit: 'yes' } }, 'has no list'],
    ['flags is not an object', { text: 'secret words', flags: [true] }, 'flags is not an object'],
    ['the input is a number', 42, 'not a string'],
    ['the input has no text', { flags: {} }, 'not a string'],
  ])('throws RUN_INPUT_INVALID without the text when %s', (_, value, message) => {
    const error = thrown(() => Reflect.apply(featurize, undefined, [input, value]))
    expect(error.code).toBe('RUN_INPUT_INVALID')
    expect(error.message).toContain(message)
    expect(error.message).not.toContain('secret')
  })

  it('gives every token k distinct hashed rows inside its block', () => {
    const tight = f.tokens({ max: 500, rows: [f.hash({ buckets: 4, k: 3 })] })
    const words = Array.from({ length: 400 }, (_, i) => `${letter(i)}${letter(Math.floor(i / 26))}q`).join(' ')
    const rows = byToken(words, tight)
    expect(rows.length).toBe(400)
    for (const token of rows) {
      expect(new Set(token).size).toBe(3)
      expect(token.every((row) => row >= 0 && row < 4)).toBe(true)
    }
    const full = byToken('alpha beta', f.tokens({ max: 4, rows: [f.hash({ buckets: 3, k: 3 })] }))
    for (const token of full) expect(token.toSorted((a, b) => a - b)).toEqual([0, 1, 2])
  })

  it('offsets hashed rows by their block and hashes each block alike', () => {
    const one = f.tokens({ max: 4, rows: [f.hash({ buckets: 32, k: 2 })] })
    const two = f.tokens({
      max: 4,
      rows: [f.flag({ name: 'a' }), f.hash({ buckets: 32, k: 2 }), f.hash({ buckets: 32, k: 2 })],
    })
    const [plain = []] = byToken('word', one)
    const [placed] = byToken('word', two)
    expect(placed).toEqual([-1, ...plain.map((row) => row + 1), ...plain.map((row) => row + 33)])
  })

  it('hashes the lowercased NFC spelling, so case and composition do not change hashed rows', () => {
    const hashOnly = f.tokens({ max: 4, rows: [f.hash({ buckets: 1_024, k: 3 })] })
    const composed = byToken('café', hashOnly)
    expect(byToken('CAFÉ', hashOnly)).toEqual(composed)
    expect(byToken(`Cafe${ACUTE}`, hashOnly)).toEqual(composed)
    expect(byToken('cafe', hashOnly)).not.toEqual(composed)
  })

  it('gives the same rows on every call', () => {
    const text = 'Same rows: 3 times!'
    expect(featurize(input, text)).toEqual(featurize(input, text))
    expect(featurize(input, text).count).toBe(tokenize(text).length)
  })

  it('matches unbuffered featurize when reusing a max-sized buffer across ASCII, Unicode, and truncated text', () => {
    const narrow = f.tokens({ max: 6, rows: [f.shape(), f.hash({ buckets: 64, k: 3 }), f.flag({ name: 'u' })] })
    const buffer = new Int32Array(narrow.max * 6).fill(99)
    for (const sample of [
      'Hello NASA 2026! iPhone? +extra tokens ignored beyond max limit',
      `café CAFÉ Cafe${ACUTE} 東京 a${ACUTE}b 12345 trailing words`,
      '   ',
    ]) {
      const unbuffered = featurize(narrow, sample)
      const buffered = featurize(narrow, sample, buffer)
      expect(buffered.count).toBe(unbuffered.count)
      expect(buffered.slots).toBe(unbuffered.slots)
      expect(buffered.rows.subarray(0, buffered.count * buffered.slots)).toEqual(unbuffered.rows)
    }
  })
})

describe('featurize at the cut', () => {
  const pieces = ['a', 'B', '9', ' ', '\n', '.', '_', 'é', 'ß', 'İ', '東', '😀', '𝒳', '\u00a0']
  pieces.push(ACUTE, EMOJI_STYLE, LONE_HIGH, LONE_LOW)
  const rows = [f.shape(), f.flag({ name: 'unit' }), f.hash({ buckets: 16, k: 3 }), f.flag({ name: 'off' })]

  it('gives the rows of the whole text cut at max, with and without flags and a buffer of any size', () => {
    const random = testRandom(11)
    for (let round = 0; round < 1_500; round++) {
      const definition = f.tokens({ max: 1 + Math.floor(random() * 12), rows })
      let text = ''
      for (let n = Math.floor(random() * 40); n > 0; n--) text += pieces[Math.floor(random() * pieces.length)] ?? ''
      const unit = tokenize(text).map(() => random() < 0.5)
      const inputs: [ModelInput, Record<string, boolean[]>][] = [
        [text, {}],
        [{ text }, {}],
        [{ text, flags: {} }, {}],
        [{ text, flags: { unit } }, { unit }],
      ]
      for (const [value, flags] of inputs) {
        const expected = expectedRows(definition, text, flags)
        // Exact, so a caller without a buffer may keep the rows or read their length.
        expect(featurize(definition, value)).toEqual(expected)
        const needed = expected.rows.length
        for (const length of [needed - 1, needed, needed + 3, definition.max * expected.slots]) {
          if (length < 0) continue
          const buffer = new Int32Array(length).fill(99)
          const result = featurize(definition, value, buffer)
          expect(result.rows === buffer).toBe(length >= needed)
          expect(result.count).toBe(expected.count)
          expect(result.rows.subarray(0, needed)).toEqual(expected.rows)
        }
      }
    }
  })

  it.each([
    ['a mark after the last kept token', `one two${ACUTE} three`],
    ['CJK and marks', `東京${ACUTE} は${EMOJI_STYLE} 大きい`],
    ['a lone high surrogate', `a ${LONE_HIGH}${LONE_LOW.repeat(2)}`],
    ['a lone low surrogate', `a ${LONE_LOW}${LONE_HIGH}b`],
    ['a high surrogate that ends the text', `a b${LONE_HIGH}`],
  ])('cuts at %s where the whole text would', (_, text) => {
    for (const max of [1, 2, 3]) {
      const definition = f.tokens({ max, rows })
      expect(featurize(definition, text)).toEqual(expectedRows(definition, text))
      const unit = tokenize(text).map(() => true)
      expect(featurize(definition, { text, flags: { unit } })).toEqual(expectedRows(definition, text, { unit }))
    }
  })

  it('returns fresh rows on every call without a buffer', () => {
    const first = featurize(input, 'one two')
    const kept = first.rows.slice()
    expect(featurize(input, 'three four').rows).not.toBe(first.rows)
    expect(first.rows).toEqual(kept)
  })

  it('reads no text past the cut without flags', () => {
    const text = 'word '.repeat(20_000)
    const read = vi.spyOn(String.prototype, 'charCodeAt')
    try {
      expect(featurize(input, text).count).toBe(8)
      expect(read.mock.calls.length).toBeLessThan(1_000)
    } finally {
      read.mockRestore()
    }
  })

  it('counts every token of a huge text for its flags without a substring per token', () => {
    const text = 'word '.repeat(20_000)
    const unit = Array.from({ length: 20_000 }, (_, t) => t % 2 === 0)
    const cut = vi.spyOn(String.prototype, 'slice')
    try {
      expect(featurize(input, { text, flags: { unit } }).count).toBe(8)
      expect(cut.mock.calls.length).toBeLessThan(100)
    } finally {
      cut.mockRestore()
    }
    const error = thrown(() => featurize(input, { text, flags: { unit: unit.slice(1) } }))
    expect(error.message).toBe(
      "RUN_INPUT_INVALID: flag 'unit' has 19999 entries, expected 20000 booleans, one per token",
    )
  })
})

describe('shape row', () => {
  it.each([
    ['word', SHAPE_CLASS.lower],
    ['NASA', SHAPE_CLASS.upper],
    ['A', SHAPE_CLASS.upper],
    ['Hello', SHAPE_CLASS.title],
    ['Élan', SHAPE_CLASS.title],
    ['ǅemal', SHAPE_CLASS.title],
    ['iPhone', SHAPE_CLASS.mixed],
    ['McDonald', SHAPE_CLASS.mixed],
    ['東京', SHAPE_CLASS.caseless],
    ['العربية', SHAPE_CLASS.caseless],
    [`${ACUTE}a`, SHAPE_CLASS.lower],
    ['2026', SHAPE_CLASS.digits],
    ['?', SHAPE_CLASS.punctuation],
    ['¿', SHAPE_CLASS.punctuation],
    ['+', SHAPE_CLASS.other],
    [`❤${EMOJI_STYLE}`, SHAPE_CLASS.other],
    ['²', SHAPE_CLASS.other],
    ['', SHAPE_CLASS.other],
    ['𝐀𝐛', SHAPE_CLASS.title],
    ['a𝐁', SHAPE_CLASS.mixed],
    ['xY'.repeat(50), SHAPE_CLASS.mixed],
    [`a${LONE_HIGH}`, SHAPE_CLASS.lower],
    [LONE_HIGH, SHAPE_CLASS.other],
  ])('classes %s as %i', (text, expected) => {
    expect(shapeClass(text)).toBe(expected)
  })

  it.each([
    ['a', 0],
    ['ab', 1],
    ['abc', 2],
    ['abcd', 2],
    ['abcde', 3],
    ['abcdefg', 3],
    ['abcdefgh', 4],
    ['internationalisation', 4],
    ['𝒳𝒳', 1],
    ['', 0],
    [`a${LONE_HIGH}`, 1],
    [`${LONE_LOW}a`, 1],
    ['𝒳'.repeat(7), 3],
    ['𝒳'.repeat(8), 4],
    ['東'.repeat(300), 4],
  ])('puts %s in length bucket %i by code points', (text, bucket) => {
    expect(lengthBucket(text)).toBe(bucket)
  })
})

describe('Unicode direct hashing parity', () => {
  const encoder = new TextEncoder()
  const buckets = 65_536

  it('matches SPEC hashing for every one of the 1,114,112 Unicode code points (k=2 and single-lane)', () => {
    const out = new Int32Array(2)
    const basis1 = fnvBasis(1)
    const diffs: string[] = []
    for (let point = 0; point < 0x110000; point++) {
      const char = String.fromCodePoint(point)
      const normalized = char.toLowerCase().normalize('NFC')
      const expected = encoder.encode(normalized)
      const h0 = fnv1aBytes(expected, FNV_BASIS)
      const h1 = fnv1aBytes(expected, basis1)
      const r0 = h0 % buckets
      let r1 = h1 % buckets
      if (r1 === r0) r1 = (r1 + 1) % buckets

      // Verify single-lane direct range hasher and UTF-8 string fallback.
      const fast0 = tryFastHashRange(char, 0, char.length, FNV_BASIS)
      const got0 = fast0 >= 0 ? fast0 : fnv1aUtf8String(normalized, FNV_BASIS)
      const fast1 = tryFastHashRange(char, 0, char.length, basis1)
      const got1 = fast1 >= 0 ? fast1 : fnv1aUtf8String(normalized, basis1)
      if (got0 !== h0 || got1 !== h1) {
        diffs.push(`single:${point.toString(16)}`)
        if (diffs.length >= 10) break
      }

      // Verify 2-lane simultaneous direct range hasher.
      const fastTwo = tryWriteHashTwoRange(out, 0, 0, buckets, char, 0, char.length)
      if (fastTwo !== fast0 >= 0) {
        diffs.push(`flag:${point.toString(16)}`)
        if (diffs.length >= 10) break
      }
      if (fastTwo && (out[0] !== r0 || out[1] !== r1)) {
        diffs.push(`two:${point.toString(16)}`)
        if (diffs.length >= 10) break
      }
    }
    expect(diffs).toEqual([])
  })

  it('matches SPEC featurize across multi-char Latin-1, Cyrillic, Arabic, Hebrew, CJK, NFD, Greek, emoji, and lone surrogates', () => {
    const samples = [
      'Café RÉSUMÉ naïve Ünïcode ÉCOLE garçon über Straße Español µ × ÷ ÿ ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß',
      'Привет Москва программа ТЕСТ Данные Ёлка ёжик АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ абвгдежзийклмнопрстуфхцчшщъыьэюя',
      'مرحبا العربية البرنامج البيانات النموذج إسلام أحمد أإآؤئ',
      'שלום עברית אבגדהוזחטיךכלםמןנסעףפץצקרשת',
      '東京 日本語 ひらがな カタカナ ぁゖ ァヾ 한국어 각힣 프로그램 データ',
      `Cafe${ACUTE} re${ACUTE}sume${ACUTE} a${ACUTE}\u0323 \u304b\u3099 \u1112\u1161\u11ab \ud558\u11ab \u212b\u2126\uf900`,
      'ΟΔΟΣ ΣΑΣ Αθήνα Ελλάδα πρόγραμμα İstanbul',
      `😀 🚀 🔥 ❤${EMOJI_STYLE} 👨\u200d👩 𝒳y \u{16d63}\u{16d67}`,
      `${LONE_HIGH} ${LONE_LOW} a${LONE_HIGH}b 東${LONE_HIGH}京${LONE_LOW} ${LONE_HIGH}${LONE_HIGH} ${LONE_LOW}${LONE_HIGH}`,
      `é${ACUTE} Я${ACUTE} א${ACUTE} ا${ACUTE} 각${ACUTE} 東${ACUTE} a\u00df\u00b5\u00d7\u00f7`,
    ]
    const defs = [
      f.tokens({ max: 128, rows: [f.shape(), f.hash({ buckets: 64, k: 2 }), f.flag({ name: 'u' })] }),
      f.tokens({ max: 128, rows: [f.shape(), f.hash({ buckets: 64, k: 3 }), f.hash({ buckets: 17, k: 2 })] }),
      f.tokens({ max: 128, rows: [f.hash({ buckets: 8, k: 1 })] }),
    ]
    for (const def of defs) {
      const buf = new Int32Array(def.max * rowLayout(def).slots).fill(77)
      for (const sample of samples) {
        const expected = expectedRows(def, sample)
        expect(featurize(def, sample)).toEqual(expected)
        const buffered = featurize(def, sample, buf)
        expect(buffered.count).toBe(expected.count)
        expect(buffered.rows.subarray(0, expected.rows.length)).toEqual(expected.rows)
      }
    }
  })

  it('never mis-classifies flanking pairs with marks or Hangul jamo as settled', () => {
    const out = new Int32Array(2)
    const pairs = [
      `e${ACUTE}`,
      `é${ACUTE}`,
      `\u00c0\u0301`,
      `\u0418\u0306`,
      `\u0627\u0653`,
      `\u304b\u3099`,
      `\ud558\u11ab`,
      `a\u0301\u0323`,
      `東${LONE_HIGH}`,
      `${LONE_LOW}東`,
    ]
    for (const pair of pairs) {
      expect(tryFastHashRange(pair, 0, pair.length, FNV_BASIS)).toBe(-1)
      expect(tryWriteHashTwoRange(out, 0, 0, buckets, pair, 0, pair.length)).toBe(false)
    }
  })
})

describe('countTokens and tokenCount', () => {
  it('matches tokenize(text).length across scripts, marks, surrogates, and punctuation', () => {
    const samples = [
      '',
      '   \t\n\r ',
      'a',
      'Hello, World! 123...456?!',
      `1\u20e3 x ${ACUTE}a ${ACUTE}1 !${ACUTE} !${ACUTE}! a${ACUTE}b`,
      `naïve Cafe${ACUTE} 東京 ❤${EMOJI_STYLE} 𝒳y 👨\u200d👩`,
      `a${LONE_HIGH} ${LONE_LOW}b ${LONE_HIGH}${LONE_LOW} ${LONE_LOW}${LONE_HIGH}`,
      'हिन्दी русский العربية שלום 한국어',
      'a\u00a0b\u3000c',
    ]
    for (const text of samples) {
      const expected = tokenize(text).length
      expect(countTokens(text)).toBe(expected)
      expect(tokenCount(text)).toBe(expected)
      expect(tokenCount({ text })).toBe(expected)
    }
  })

  it('counts long text without slicing substrings', () => {
    const text = 'Convert 12 kg! '.repeat(7_000)
    const cut = vi.spyOn(String.prototype, 'slice')
    try {
      expect(tokenCount(text)).toBe(28_000)
      expect(cut).not.toHaveBeenCalled()
    } finally {
      cut.mockRestore()
    }
  })

  it('handles flagged long strings with non-ASCII, marks, and surrogate pairs across the cut', () => {
    const narrow = f.tokens({ max: 3, rows: [f.shape(), f.hash({ buckets: 64, k: 2 }), f.flag({ name: 'unit' })] })
    const cases = [
      `one two three${ACUTE} four 😀 five 𝒳 six`,
      `a!b!c!d!e!f!`,
      `東京 日本語 한국어 😀 🚀 🔥 ${LONE_HIGH} ${LONE_LOW}`,
      `123 456 789${ACUTE}012 trailing`,
      `alpha beta gamma${EMOJI_STYLE} delta`,
    ]
    for (const text of cases) {
      const tokens = tokenize(text)
      const unit = tokens.map((_, i) => i % 2 === 1)
      expect(featurize(narrow, { text, flags: { unit } })).toEqual(expectedRows(narrow, text, { unit }))
      const shortError = thrown(() => featurize(narrow, { text, flags: { unit: unit.slice(1) } }))
      expect(shortError.code).toBe('RUN_INPUT_INVALID')
      expect(shortError.message).toContain(`expected ${tokens.length} booleans`)
      const badType: unknown[] = [...unit]
      badType[badType.length - 1] = 'yes'
      const typeError = thrown(() => Reflect.apply(featurize, undefined, [narrow, { text, flags: { unit: badType } }]))
      expect(typeError.code).toBe('RUN_INPUT_INVALID')
    }
  })
})
