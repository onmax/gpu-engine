import { tokenize } from 'gpu-engine'
import type { ModelOutput } from 'gpu-engine'
import type model from './time-tags.model.ts'

export interface TimeOfDay {
  readonly day: string | undefined
  readonly hour: number | undefined
}

/** Turns a phrase and its tags, one per token of `tokenize(text)`, into a day and a 24-hour clock hour. */
export function decode(tags: ModelOutput<typeof model>, text: string): TimeOfDay {
  const dayTokens: string[] = []
  const hourTokens: string[] = []
  for (const [i, token] of tokenize(text).entries()) {
    if (tags[i] === 'day') dayTokens.push(token.text)
    if (tags[i] === 'hour') hourTokens.push(token.text.toLowerCase())
  }
  const day = dayTokens.length > 0 ? dayTokens.join(' ') : undefined
  const clock = hourTokens.map((token) => Number.parseInt(token, 10)).find((value) => !Number.isNaN(value))
  if (clock === undefined) return { day, hour: undefined }
  return { day, hour: hourTokens.includes('pm') && clock < 12 ? clock + 12 : clock }
}
