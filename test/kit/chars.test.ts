import { describe, expect, it } from 'vite-plus/test'
import {
  CLASS_DIGIT,
  CLASS_LETTER,
  CLASS_MARK,
  CLASS_OTHER,
  CLASS_SPACE,
  classOf,
  DETAIL_LOWER,
  DETAIL_NONE,
  DETAIL_PUNCTUATION,
  DETAIL_UPPER,
  detailOf,
} from '../../src/kit/chars.ts'
import { keyBytes, SHAPE_CLASS, shapeClass } from '../../src/kit/featurize.ts'
import { tokenize } from '../../src/kit/tokenize.ts'

const POINTS = 0x110000

/** 1 for every code point the property matches, by one regex over the whole of Unicode. */
function members(property: RegExp): Uint8Array {
  const found = new Uint8Array(POINTS)
  for (let from = 0; from < POINTS; from += 0x1000) {
    // A space between code points keeps two lone surrogates from forming a pair.
    const text = Array.from({ length: 0x1000 }, (_, i) => String.fromCodePoint(from + i)).join(' ')
    for (const { 0: char, index } of text.matchAll(property)) {
      // The separator itself is matched by White_Space; it sits after a code point of `width` units.
      const width = from > 0xffff ? 3 : 2
      if (index % width === 0) found[char.codePointAt(0)!] = 1
    }
  }
  return found
}

const letter = members(/\p{L}/gu)
const digit = members(/\p{Nd}/gu)
const mark = members(/\p{M}/gu)
const space = members(/\p{White_Space}/gu)
const punctuation = members(/\p{P}/gu)
const upper = members(/[\p{Lu}\p{Lt}]/gu)
const lower = members(/\p{Ll}/gu)

function expectedClass(point: number): number {
  if (letter[point]) return CLASS_LETTER
  if (digit[point]) return CLASS_DIGIT
  if (mark[point]) return CLASS_MARK
  return space[point] ? CLASS_SPACE : CLASS_OTHER
}

function expectedDetail(point: number): number {
  if (upper[point]) return DETAIL_UPPER
  if (lower[point]) return DETAIL_LOWER
  return punctuation[point] ? DETAIL_PUNCTUATION : DETAIL_NONE
}

function expectedShape(point: number): number {
  if (digit[point]) return SHAPE_CLASS.digits
  if (upper[point]) return SHAPE_CLASS.upper
  if (lower[point]) return SHAPE_CLASS.lower
  if (letter[point] || mark[point]) return SHAPE_CLASS.caseless
  return punctuation[point] ? SHAPE_CLASS.punctuation : SHAPE_CLASS.other
}

/** Whether both facts are right. Even code points are asked for the class first, odd ones for the detail first. */
function isRight(point: number): boolean {
  if (point % 2 === 0) return classOf(point) === expectedClass(point) && detailOf(point) === expectedDetail(point)
  return detailOf(point) === expectedDetail(point) && classOf(point) === expectedClass(point)
}

/** Collects the code points where `differs` is true, so a failure lists them. */
function mismatches(differs: (point: number) => boolean): string[] {
  const found: string[] = []
  for (let point = 0; point < POINTS; point++) if (differs(point)) found.push(point.toString(16))
  return found
}

describe('code point facts', () => {
  it('gives every code point the class and detail of the Unicode properties, on the first and on a later read', () => {
    expect(mismatches((point) => !isRight(point))).toEqual([])
    expect(mismatches((point) => !isRight(point))).toEqual([])
  })

  it('tokenizes and shapes every code point by those properties, lone surrogates included', () => {
    const found = mismatches((point) => {
      const char = String.fromCodePoint(point)
      const tokens = tokenize(`a${char}1`)
      const kind = expectedClass(point)
      const texts =
        kind === CLASS_SPACE
          ? ['a', '1']
          : kind === CLASS_LETTER || kind === CLASS_MARK
            ? [`a${char}`, '1']
            : kind === CLASS_DIGIT
              ? ['a', `${char}1`]
              : ['a', char, '1']
      return (
        tokens.length !== texts.length ||
        tokens.some((token, i) => token.text !== texts[i]) ||
        shapeClass(char) !== expectedShape(point)
      )
    })
    expect(found).toEqual([])
  })
})

describe('hash key', () => {
  const encoder = new TextEncoder()
  const equal = (text: string) => {
    const key = keyBytes(text)
    const expected = encoder.encode(text.toLowerCase().normalize('NFC'))
    return key.length === expected.length && key.every((byte, i) => byte === expected[i])
  }

  it('is the lowercased NFC text of every code point, alone and between East Asian letters', () => {
    expect(
      mismatches((point) => {
        const char = String.fromCodePoint(point)
        return !equal(char) || !equal(`각${char}東`)
      }),
    ).toEqual([])
  })

  it('composes every canonical decomposition, whole and after its first composition', () => {
    const found = mismatches((point) => {
      const char = String.fromCodePoint(point)
      const parts = char.normalize('NFD')
      if (parts === char) return false
      const last = Array.from(parts).at(-1)!
      return !equal(parts) || !equal(`東${parts}`) || !equal(parts.slice(0, -last.length).normalize('NFC') + last)
    })
    expect(found).toEqual([])
  })

  it.each([
    ['a final sigma', 'ΟΔΟΣ'],
    ['a sigma before a letter', 'ΣΑΣ東'],
    ['a dotted capital I', 'İstanbul'],
    ['Hangul jamo', '\u1112\u1161\u11ab'],
    ['a syllable and a trailing jamo', '\ud558\u11ab'],
    ['a kana and its voiced sound mark', '\u304b\u3099'],
    ['singletons', '\u212b\u2126\uf900'],
    ['marks out of canonical order', 'a\u0301\u0323'],
    ['a composing vowel outside the BMP', '\u{16d63}\u{16d67}'],
    ['lone surrogates', '東\ud800京\udc00'],
    ['nothing', ''],
  ])('keeps the key of %s', (_, text) => {
    expect(equal(text)).toBe(true)
  })
})
