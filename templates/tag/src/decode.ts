// Turns the tags into the result an app uses. The eval scores this result, and the shipped entry returns it.
import { tokenize } from 'gpu-engine'
import type model from '../NEW_MODEL_NAME.model.ts'

export type Tag = (typeof model)['head']['labels'][number]

export interface Result {
  /** The first number tagged `count`. */
  readonly count: number | null
  /** The first word tagged `item`. */
  readonly item: string | null
}

export function decode(tags: readonly Tag[], input: string): Result {
  // Only the first tokens have tags, so a long text is cut after them. The cut can change its last two tokens: when they
  // are needed, read the whole text.
  const cut = 32 * tags.length
  let tokens = tokenize(input.slice(0, cut))
  if (cut < input.length && tokens.length < tags.length + 2) tokens = tokenize(input)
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
