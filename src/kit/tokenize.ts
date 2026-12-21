// The tokenizer shared by the trainer and every runtime. Owner: K1.

import type { Token } from '../types.ts'

const NONE = 0
const CLASS_LETTER = 1
const CLASS_DIGIT = 2
const CLASS_MARK = 3
const CLASS_SPACE = 4
const CLASS_OTHER = 5

const LETTER = /^\p{L}$/u
const DIGIT = /^\p{Nd}$/u
const MARK = /^\p{M}$/u
const SPACE = /^\p{White_Space}$/u

// ASCII code point classes (0..127), matching \p{L}, \p{Nd}, \p{M} (none in ASCII) and \p{White_Space}.
const ASCII_CLASS = new Uint8Array(0x80)
for (let code = 0; code < 0x80; code++) {
  if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) ASCII_CLASS[code] = CLASS_LETTER
  else if (code >= 48 && code <= 57) ASCII_CLASS[code] = CLASS_DIGIT
  else if (code === 32 || (code >= 9 && code <= 13)) ASCII_CLASS[code] = CLASS_SPACE
  else ASCII_CLASS[code] = CLASS_OTHER
}

function classOf(char: string): number {
  if (LETTER.test(char)) return CLASS_LETTER
  if (DIGIT.test(char)) return CLASS_DIGIT
  if (MARK.test(char)) return CLASS_MARK
  if (SPACE.test(char)) return CLASS_SPACE
  return CLASS_OTHER
}

/** Calls `onToken(start, end, ascii)` for up to `max` tokens without allocating Token objects or substrings. */
export function scanTokenSpans(
  text: string,
  max: number,
  onToken: (start: number, end: number, ascii: boolean) => void,
): number {
  if (max <= 0) return 0
  const length = text.length
  let current = NONE
  let start = 0
  let ascii = true
  let count = 0
  let i = 0
  while (i < length) {
    const code = text.charCodeAt(i)
    let kind: number
    let units = 1
    if (code < 0x80) {
      kind = ASCII_CLASS[code]!
    } else {
      if (code >= 0xd800 && code <= 0xdbff && i + 1 < length) {
        const low = text.charCodeAt(i + 1)
        if (low >= 0xdc00 && low <= 0xdfff) units = 2
      }
      kind = classOf(text.slice(i, i + units))
    }
    const joins = current !== NONE && (kind === CLASS_MARK || (kind === current && kind !== CLASS_OTHER))
    if (joins) {
      if (code >= 0x80) ascii = false
    } else {
      if (current !== NONE) {
        onToken(start, i, ascii)
        if (++count === max) return count
      }
      if (kind === CLASS_SPACE) {
        current = NONE
      } else {
        current = kind === CLASS_MARK ? CLASS_LETTER : kind
        start = i
        ascii = code < 0x80
      }
    }
    i += units
  }
  if (current !== NONE) {
    onToken(start, length, ascii)
    count++
  }
  return count
}

/** Splits text into runs of letters and marks, runs of digits, and each other non-space character. */
export function tokenize(text: string): Token[] {
  const tokens: Token[] = []
  const length = text.length
  let current = NONE
  let start = 0
  let i = 0
  while (i < length) {
    const code = text.charCodeAt(i)
    let kind: number
    let units = 1
    if (code < 0x80) {
      kind = ASCII_CLASS[code]!
    } else {
      if (code >= 0xd800 && code <= 0xdbff && i + 1 < length) {
        const low = text.charCodeAt(i + 1)
        if (low >= 0xdc00 && low <= 0xdfff) units = 2
      }
      kind = classOf(text.slice(i, i + units))
    }
    const joins = current !== NONE && (kind === CLASS_MARK || (kind === current && kind !== CLASS_OTHER))
    if (!joins) {
      if (current !== NONE) tokens.push({ text: text.slice(start, i), start, end: i })
      if (kind === CLASS_SPACE) {
        current = NONE
      } else {
        current = kind === CLASS_MARK ? CLASS_LETTER : kind
        start = i
      }
    }
    i += units
  }
  if (current !== NONE) tokens.push({ text: text.slice(start, length), start, end: length })
  return tokens
}
