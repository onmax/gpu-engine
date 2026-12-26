// The decode step of templates/tag and examples/tag reads only the start of a long text. The result is the one of the
// plain path, which tokenizes the whole text, and no text makes it tokenize more than twice.

import { beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { decode as exampleDecode } from '../../examples/tag/src/decode.ts'
import type { Tag as ExampleTag } from '../../examples/tag/src/decode.ts'
import { tokenize } from '../../src/kit/tokenize.ts'
import { decode as templateDecode } from '../../templates/tag/src/decode.ts'
import type { Tag as TemplateTag } from '../../templates/tag/src/decode.ts'

/** The length of each text decode tokenized. A third call throws, so a loop fails the test instead of hanging it. */
const tokenized = vi.hoisted((): number[] => [])
vi.mock('gpu-engine', async (original) => {
  const library = await original<typeof import('../../src/index.ts')>()
  return {
    ...library,
    tokenize(text: string) {
      if (tokenized.push(text.length) > 2) throw new Error('decode tokenized a text more than twice')
      return library.tokenize(text)
    },
  }
})

beforeEach(() => {
  tokenized.length = 0
})

const MAX = 16
const templateTags: readonly TemplateTag[] = ['count', 'item', 'other']
const exampleTags: readonly ExampleTag[] = ['amount', 'from', 'to', 'none']

function plainTemplate(tags: readonly TemplateTag[], input: string) {
  const words = tokenize(input)
    .slice(0, tags.length)
    .map((token) => token.text)
  const count = words.find((word, index) => tags[index] === 'count' && /^\p{Nd}+$/u.test(word))
  return {
    count: count === undefined ? null : Number(count),
    item: words.find((_, index) => tags[index] === 'item') ?? null,
  }
}

function plainExample(tags: readonly ExampleTag[], input: string) {
  const tokens = tokenize(input).slice(0, tags.length)
  const text = (wanted: ExampleTag) => {
    const first = tokens.findIndex((_, index) => tags[index] === wanted)
    if (first === -1) return null
    const after = tokens.findIndex((_, index) => index > first && tags[index] !== wanted)
    return input.slice(tokens[first]?.start, tokens.at(after === -1 ? -1 : after - 1)?.end)
  }
  const amount = Number(text('amount')?.replaceAll(',', '') ?? Number.NaN)
  return { amount: Number.isFinite(amount) ? amount : null, from: text('from'), to: text('to') }
}

function random(seed: number): () => number {
  let state = seed
  return () => (state = (Math.imul(state, 1103515245) + 12345) >>> 0) / 2 ** 32
}

/** Checks both decode steps on `input` with random tags, as many as a model that reads `max` tokens gives. */
function check(input: string, next: () => number, max = MAX): void {
  const count = Math.min(tokenize(input).length, max)
  const pick = <T>(list: readonly T[]) => Array.from({ length: count }, () => list[Math.floor(next() * list.length)]!)
  const ofTemplate = pick(templateTags)
  tokenized.length = 0
  expect(templateDecode(ofTemplate, input)).toEqual(plainTemplate(ofTemplate, input))
  // Every tag the same: the result ends at the last token the model read.
  const last = ofTemplate.map((_, index): TemplateTag => (index === count - 1 ? 'item' : 'other'))
  tokenized.length = 0
  expect(templateDecode(last, input)).toEqual(plainTemplate(last, input))
  for (const tags of [pick(exampleTags), Array.from({ length: count }, (): ExampleTag => 'from')]) {
    tokenized.length = 0
    expect(exampleDecode(tags, input)).toEqual(plainExample(tags, input))
  }
}

// A letter and a mark outside the BMP, lone surrogates, combining marks, joiners, spaces of every kind.
const PIECES = [
  'a',
  'kg ',
  '12',
  ' 7 ',
  ',',
  '.',
  ' ',
  '\n',
  '\u00A0',
  '\u{1D49C}',
  '\u{1D165}',
  '\u{1F600}',
  '\uD83D',
  '\uDC00',
  'e\u0301',
  '\u0301',
  '\u200D',
  '\u4E2D',
  '\u0663',
]

describe('decode of the tag template and example', () => {
  it('gives the result of the whole text on random text', () => {
    const next = random(7)
    for (let round = 0; round < 6000; round++) {
      const length = next() * (round % 2 ? 60 : 900)
      let text = ''
      while (text.length < length) {
        text += PIECES[Math.floor(next() * PIECES.length)]!.repeat(next() < 0.03 ? 300 : 1)
      }
      check(text, next, round % 3 ? MAX : 1 + Math.floor(next() * 4))
    }
  })

  it('gives the result of the whole text wherever the cut falls', () => {
    const next = random(11)
    const cut = 32 * MAX
    for (const piece of PIECES) {
      for (let before = 0; before <= MAX + 2; before++) {
        for (let gap = -4; gap <= 2; gap++) {
          const head = 'b '.repeat(before)
          const fill = cut - head.length + gap
          for (const filler of [' ', 'c']) check(head + filler.repeat(fill) + piece.repeat(6) + ' end', next)
        }
      }
    }
  })

  it.each([
    ['no text', ''],
    ['300 spaces', ' '.repeat(300)],
    ['100,000 spaces and line ends', ' \n\t\u00A0\u3000'.repeat(20_000)],
    ['a word after 100,000 spaces', `${' '.repeat(100_000)}kg`],
    ['one word of 100,000 letters', 'a'.repeat(100_000)],
    ['one letter with 100,000 marks', `a${'\u0301'.repeat(100_000)}`],
    ['100,000 lone surrogates', '\uD83D'.repeat(100_000)],
  ])('ends on %s', (_, text) => {
    check(text, random(3))
  })

  it('reads only the start of a long text', () => {
    const text = 'convert 12 kg to pounds '.repeat(5000)
    const tags = Array.from({ length: MAX }, () => 'other' as const)
    templateDecode(tags, text)
    exampleDecode(
      Array.from({ length: MAX }, () => 'none' as const),
      text,
    )
    expect(tokenized).toEqual([32 * MAX, 32 * MAX])
  })

  it('skips leading ASCII whitespace before slicing a long text', () => {
    const text = `${' '.repeat(2000)}convert 12 kg to pounds ${'x '.repeat(250_000)}`
    const templateInputTags: readonly TemplateTag[] = ['other', 'count', 'item', ...Array(MAX - 3).fill('other')]
    const exampleInputTags: readonly ExampleTag[] = [
      'none',
      'amount',
      'from',
      'none',
      'to',
      ...Array(MAX - 5).fill('none'),
    ]

    tokenized.length = 0
    expect(templateDecode(templateInputTags, text)).toEqual(plainTemplate(templateInputTags, text))
    expect(tokenized).toEqual([32 * MAX])

    tokenized.length = 0
    expect(exampleDecode(exampleInputTags, text)).toEqual(plainExample(exampleInputTags, text))
    expect(tokenized).toEqual([32 * MAX])
  })

  it('bounds the second scan past a long leading token in a long text', () => {
    const text = `https://example.com/${'a'.repeat(1000)} convert 12 kg to pounds ${'x '.repeat(250_000)}`
    const templateInputTags: readonly TemplateTag[] = [
      ...Array(9).fill('other'),
      'other',
      'count',
      'item',
      ...Array(MAX - 12).fill('other'),
    ]
    const exampleInputTags: readonly ExampleTag[] = [
      ...Array(9).fill('none'),
      'none',
      'amount',
      'from',
      'none',
      'to',
      ...Array(MAX - 14).fill('none'),
    ]

    tokenized.length = 0
    expect(templateDecode(templateInputTags, text)).toEqual(plainTemplate(templateInputTags, text))
    expect(tokenized).toHaveLength(2)
    expect(Math.max(...tokenized)).toBeLessThan(2000)

    tokenized.length = 0
    expect(exampleDecode(exampleInputTags, text)).toEqual(plainExample(exampleInputTags, text))
    expect(tokenized).toHaveLength(2)
    expect(Math.max(...tokenized)).toBeLessThan(2000)
  })

  it('trims trailing ASCII whitespace without re-tokenizing the tail', () => {
    const shortWithTail = `convert 12 kg${' '.repeat(100_000)}`
    const shortTags: readonly ExampleTag[] = ['none', 'amount', 'from']
    tokenized.length = 0
    expect(exampleDecode(shortTags, shortWithTail)).toEqual(plainExample(shortTags, shortWithTail))
    expect(tokenized).toEqual([32 * shortTags.length])

    const longWordWithTail = `${'a'.repeat(600)}${' '.repeat(100_000)}`
    const oneTag: readonly TemplateTag[] = ['item']
    tokenized.length = 0
    expect(templateDecode(oneTag, longWordWithTail)).toEqual(plainTemplate(oneTag, longWordWithTail))
    expect(tokenized).toEqual([32, 600])
  })

  it.each([
    ['leading spaces before a combining mark', `${' '.repeat(2000)}12 kg\u0301 to lb ${'x '.repeat(20_000)}`],
    ['long ASCII token joined by a combining mark', `${'a'.repeat(600)}\u0301 12 kg to lb ${'x '.repeat(5000)}`],
    ['long ASCII token followed by a non-BMP combining mark', `${'a'.repeat(600)}\u{1D165} 12 kg to lb`],
    ['long ASCII token followed by emoji', `${'a'.repeat(600)}\u{1F600} 12 kg to lb`],
    ['leading non-ASCII spaces', `${'\u00A0'.repeat(600)}12 kg to lb`],
  ])('matches plain tokenize on %s', (_, text) => {
    check(text, random(19))
  })
})
