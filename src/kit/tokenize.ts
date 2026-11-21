// The tokenizer shared by the trainer and every runtime. Owner: K1.

import type { Token } from '../types.ts'

/** Splits text into runs of letters and marks, runs of digits, and each other non-space character. */
export function tokenize(_text: string): Token[] {
  throw new Error('not implemented: K1')
}
