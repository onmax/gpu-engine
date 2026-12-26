// Turns the tags into the result an app uses. The eval scores this result, and the shipped entry returns it.
import { tokenize } from 'gpu-engine'
import type { Token } from 'gpu-engine'
import type model from '../unit-phrases.model.ts'

export type Tag = (typeof model)['head']['labels'][number]

export interface Result {
  /** The number in the first run of tokens tagged `amount`, commas dropped, or null. */
  readonly amount: number | null
  /** The text of the first run of tokens tagged `from`, the unit converted from. */
  readonly from: string | null
  /** The text of the first run of tokens tagged `to`, the unit converted to. */
  readonly to: string | null
}

/** The text of the first run of consecutive tokens tagged `wanted`, as it stands in the input. */
function span(tags: readonly Tag[], tokens: readonly Token[], input: string, wanted: Tag): string | null {
  let start = -1
  let end = -1
  for (const [index, tag] of tags.entries()) {
    const token = tokens[index]
    if (token === undefined) break
    if (tag === wanted) {
      if (start === -1) start = token.start
      end = token.end
    } else if (start !== -1) break
  }
  return start === -1 ? null : input.slice(start, end)
}

export function decode(tags: readonly Tag[], input: string): Result {
  // Only the first tokens have tags, so a long text is cut after them. The cut can change its last two tokens: when they
  // are needed, read the whole text.
  const cut = 32 * tags.length
  let tokens = tokenize(input.slice(0, cut))
  if (cut < input.length && tokens.length < tags.length + 2) tokens = tokenize(input)
  const amountText = span(tags, tokens, input, 'amount')
  const amount = amountText === null ? Number.NaN : Number(amountText.replaceAll(',', ''))
  return {
    amount: Number.isFinite(amount) ? amount : null,
    from: span(tags, tokens, input, 'from'),
    to: span(tags, tokens, input, 'to'),
  }
}
