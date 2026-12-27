// Unicode facts of a code point, asked from the regexes once and then read from a table. Owner: K1.

export const CLASS_LETTER = 1
export const CLASS_DIGIT = 2
export const CLASS_MARK = 3
export const CLASS_SPACE = 4
export const CLASS_OTHER = 5

export const DETAIL_NONE = 1
export const DETAIL_UPPER = 2
export const DETAIL_LOWER = 3
export const DETAIL_PUNCTUATION = 4

const LETTER = /^\p{L}$/u
const DIGIT = /^\p{Nd}$/u
const MARK = /^\p{M}$/u
const SPACE = /^\p{White_Space}$/u
const PUNCTUATION = /^\p{P}$/u
const UPPER = /^[\p{Lu}\p{Lt}]$/u
const LOWER = /^\p{Ll}$/u

const CLASS_BITS = 7
const DETAIL_SHIFT = 3

// One byte per code point: the class in bits 0 to 2, the detail in bits 3 to 5, 0 where not asked yet. A block of 0x1000
// code points is allocated on its first use: one or two blocks (4 KB each) for an alphabet, 1.1 MB when text has used
// all 272 blocks of Unicode. ASCII text never gets here.
const BLOCK_SHIFT = 12
const BLOCK_SIZE = 1 << BLOCK_SHIFT
const blocks: (Uint8Array | undefined)[] = []

/** The tokenizer class of a code point, a `CLASS_*` value. */
export function classOf(point: number): number {
  const block = (blocks[point >> BLOCK_SHIFT] ??= new Uint8Array(BLOCK_SIZE))
  const at = point & (BLOCK_SIZE - 1)
  const known = block[at]! & CLASS_BITS
  if (known !== 0) return known
  const char = String.fromCodePoint(point)
  let kind = CLASS_OTHER
  if (LETTER.test(char)) kind = CLASS_LETTER
  else if (DIGIT.test(char)) kind = CLASS_DIGIT
  else if (MARK.test(char)) kind = CLASS_MARK
  else if (SPACE.test(char)) kind = CLASS_SPACE
  block[at] = kind
  return kind
}

/** The case of a letter or whether a code point is punctuation, a `DETAIL_*` value. */
export function detailOf(point: number): number {
  const index = point >> BLOCK_SHIFT
  const at = point & (BLOCK_SIZE - 1)
  const existing = blocks[index]
  if (existing !== undefined) {
    const known = existing[at]! >> DETAIL_SHIFT
    if (known !== 0) return known
  }
  const kind = classOf(point)
  const block = blocks[index]!
  const char = String.fromCodePoint(point)
  let detail = DETAIL_NONE
  // The general categories are disjoint: only a letter has a case, and only the class other holds punctuation.
  if (kind === CLASS_LETTER) detail = UPPER.test(char) ? DETAIL_UPPER : LOWER.test(char) ? DETAIL_LOWER : DETAIL_NONE
  else if (kind === CLASS_OTHER && PUNCTUATION.test(char)) detail = DETAIL_PUNCTUATION
  block[at] = kind | (detail << DETAIL_SHIFT)
  return detail
}
