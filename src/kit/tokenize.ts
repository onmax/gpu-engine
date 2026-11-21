// The tokenizer shared by the trainer and every runtime. Owner: K1.

import type { Token } from '../types.ts'

type CodePointClass = 'letter' | 'digit' | 'mark' | 'space' | 'other'
type TokenClass = 'letter' | 'digit' | 'other'

const LETTER = /^\p{L}$/u
const DIGIT = /^\p{Nd}$/u
const MARK = /^\p{M}$/u
const SPACE = /^\p{White_Space}$/u

function classOf(char: string): CodePointClass {
  if (LETTER.test(char)) return 'letter'
  if (DIGIT.test(char)) return 'digit'
  if (MARK.test(char)) return 'mark'
  if (SPACE.test(char)) return 'space'
  return 'other'
}

/** Splits text into runs of letters and marks, runs of digits, and each other non-space character. */
export function tokenize(text: string): Token[] {
  const tokens: Token[] = []
  let current: TokenClass | undefined
  let start = 0
  let offset = 0
  const close = () => {
    if (current !== undefined) tokens.push({ text: text.slice(start, offset), start, end: offset })
    current = undefined
  }
  for (const char of text) {
    const kind = classOf(char)
    const joins = current !== undefined && (kind === 'mark' || (kind === current && kind !== 'other'))
    if (!joins) {
      close()
      if (kind !== 'space') {
        current = kind === 'mark' ? 'letter' : kind
        start = offset
      }
    }
    offset += char.length
  }
  close()
  return tokens
}
