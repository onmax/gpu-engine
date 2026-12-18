import { describe, expect, it } from 'vite-plus/test'
import { tokenize } from '../../src/kit/tokenize.ts'

// Invisible code points, spelled out so no editor or formatter can normalise them away.
const ACUTE = String.fromCodePoint(0x301)
const EMOJI_STYLE = String.fromCodePoint(0xfe0f)
const IDEOGRAPHIC_SPACE = String.fromCodePoint(0x3000)
const JOINER = String.fromCodePoint(0x200d)
const KEYCAP = String.fromCodePoint(0x20e3)
const NO_BREAK_SPACE = String.fromCodePoint(0xa0)

const texts = (text: string) => tokenize(text).map((token) => token.text)

describe('tokenize', () => {
  it('splits runs of letters, runs of digits and each other character, keeping case', () => {
    expect(texts('Hello, World!')).toEqual(['Hello', ',', 'World', '!'])
    expect(texts('3km e-mail')).toEqual(['3', 'km', 'e', '-', 'mail'])
    expect(texts('12 kg to Pounds')).toEqual(['12', 'kg', 'to', 'Pounds'])
  })

  it('makes every punctuation character its own token', () => {
    expect(texts("don't stop?!..")).toEqual(['don', "'", 't', 'stop', '?', '!', '.', '.'])
    expect(texts('(a)[b]')).toEqual(['(', 'a', ')', '[', 'b', ']'])
  })

  it('gives UTF-16 offsets that slice the original text', () => {
    const text = `naïve Cafe${ACUTE} 東京 ❤${EMOJI_STYLE} 𝒳y`
    const tokens = tokenize(text)
    expect(tokens.map(({ text: spelled, start, end }) => [spelled, start, end])).toEqual([
      ['naïve', 0, 5],
      [`Cafe${ACUTE}`, 6, 11],
      ['東京', 12, 14],
      [`❤${EMOJI_STYLE}`, 15, 17],
      ['𝒳y', 18, 21],
    ])
    for (const token of tokens) expect(text.slice(token.start, token.end)).toBe(token.text)
  })

  it('keeps letters of any script with their combining marks in one token', () => {
    expect(texts('हिन्दी русский العربية')).toEqual(['हिन्दी', 'русский', 'العربية'])
    expect(texts('ǅemal')).toEqual(['ǅemal'])
  })

  it('joins a mark to the token before it, and starts a letter run with a leading mark', () => {
    expect(texts(`1${KEYCAP} x`)).toEqual([`1${KEYCAP}`, 'x'])
    expect(texts(`${ACUTE}a b`)).toEqual([`${ACUTE}a`, 'b'])
  })

  it('never splits a surrogate pair, and keeps a joiner as its own token', () => {
    expect(texts(`👨${JOINER}👩`)).toEqual(['👨', JOINER, '👩'])
    expect(tokenize('𝒳')).toEqual([{ text: '𝒳', start: 0, end: 2 }])
  })

  it('treats digits that are not decimal digits as other characters', () => {
    expect(texts('x²½ 42')).toEqual(['x', '²', '½', '42'])
  })

  it('splits on any Unicode space and returns nothing for empty or blank text', () => {
    expect(texts(`a${NO_BREAK_SPACE}b${IDEOGRAPHIC_SPACE}c\td\ne`)).toEqual(['a', 'b', 'c', 'd', 'e'])
    expect(tokenize('')).toEqual([])
    expect(tokenize('  \t\n ')).toEqual([])
  })
})
