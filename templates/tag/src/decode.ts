// Turns the tags into the result an app uses. The eval scores this result, and the shipped entry returns it.
import { tokenize } from 'gpu-engine'
import type { Token } from 'gpu-engine'
import type model from '../NEW_MODEL_NAME.model.ts'

export type Tag = (typeof model)['head']['labels'][number]

export interface Result {
  /** The first number tagged `count`. */
  readonly count: number | null
  /** The first word tagged `item`. */
  readonly item: string | null
}

const MAX_SCAN = 16_384

function isAsciiSpace(code: number): boolean {
  return code === 32 || (code >= 9 && code <= 13)
}

function asciiClass(code: number): number {
  if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) return 1
  if (code >= 48 && code <= 57) return 2
  if (code === 32 || (code >= 9 && code <= 13)) return 4
  return 5
}

/** End offset covering `need` complete ASCII tokens from `start`, or `limit` on non-ASCII or beyond `MAX_SCAN`. */
function scanAsciiEnd(input: string, start: number, limit: number, need: number): number {
  const stop = Math.min(limit, start + MAX_SCAN)
  let current = 0
  let count = 0
  for (let i = start; i < stop; i++) {
    const code = input.charCodeAt(i)
    if (code >= 0x80) return limit
    const kind = asciiClass(code)
    if (current !== 0 && kind === current && kind !== 5) continue
    if (current !== 0 && ++count === need) return i
    current = kind === 4 ? 0 : kind
  }
  return limit
}

export function decode(tags: readonly Tag[], input: string): Result {
  if (tags.length === 0) return { count: null, item: null }
  // Only the first tokens have tags, so a long text is cut after them. The cut can change its last two tokens: when they
  // are needed, scan forward to a safe boundary before the second tokenize call.
  const cut = 32 * tags.length
  let tokens: readonly Token[]
  if (input.length <= cut) {
    tokens = tokenize(input)
  } else {
    const length = input.length
    let start = 0
    while (start < length && isAsciiSpace(input.charCodeAt(start))) start++
    if (start === length) return { count: null, item: null }
    const end = Math.min(length, start + cut)
    tokens = tokenize(start === 0 && end === length ? input : input.slice(start, end))
    if (end < length && tokens.length < tags.length + 2) {
      let limit = length
      while (limit > start && isAsciiSpace(input.charCodeAt(limit - 1))) limit--
      if (limit > end) {
        const nextEnd = scanAsciiEnd(input, start, limit, tags.length)
        tokens = tokenize(start === 0 && nextEnd === length ? input : input.slice(start, nextEnd))
      }
    }
  }
  let count: number | null = null
  let item: string | null = null
  for (const [index, tag] of tags.entries()) {
    const text = tokens[index]?.text
    if (text === undefined) break
    if (tag === 'count' && count === null && /^\p{Nd}+$/u.test(text)) count = Number(text)
    if (tag === 'item' && item === null) item = text
  }
  return { count, item }
}
