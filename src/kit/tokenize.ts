// The tokenizer shared by the trainer and every runtime. Owner: K1.

import type { Token } from '../types.ts'
import { CLASS_DIGIT, CLASS_LETTER, CLASS_MARK, CLASS_OTHER, CLASS_SPACE, classOf } from './chars.ts'

const NONE = 0

// ASCII code point classes (0..127), matching \p{L}, \p{Nd}, \p{M} (none in ASCII) and \p{White_Space}.
const ASCII_CLASS = new Uint8Array(0x80)
for (let code = 0; code < 0x80; code++) {
  if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) ASCII_CLASS[code] = CLASS_LETTER
  else if (code >= 48 && code <= 57) ASCII_CLASS[code] = CLASS_DIGIT
  else if (code === 32 || (code >= 9 && code <= 13)) ASCII_CLASS[code] = CLASS_SPACE
  else ASCII_CLASS[code] = CLASS_OTHER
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
      // A lone surrogate is its own code point.
      const point = text.codePointAt(i)!
      if (point > 0xffff) units = 2
      kind = classOf(point)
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
      // A lone surrogate is its own code point.
      const point = text.codePointAt(i)!
      if (point > 0xffff) units = 2
      kind = classOf(point)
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
