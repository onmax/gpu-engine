import { describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { tag } from '../../src/heads/tag.ts'
import { tagTrain } from '../../src/heads/tag.train.ts'
import type { TagHead } from '../../src/types.ts'

const head: TagHead = { kind: 'tag', labels: ['amount', 'from', 'to', 'none'] }

function codeOf(run: () => unknown): string | undefined {
  try {
    run()
  } catch (error) {
    return error instanceof GpuEngineError ? error.diagnostic.code : 'not a GpuEngineError'
  }
  return undefined
}

describe('tag decode', () => {
  it('returns the label with the largest logit for every token', () => {
    const logits = Float32Array.from([0, 3, 1, -1, 2, 0, 0, 5, -1, -2, -3, -0.5])
    expect(tag.decode(head, logits, 3)).toEqual(['from', 'none', 'none'])
  })

  it('takes the first label on a tie and returns nothing for zero tokens', () => {
    expect(tag.decode(head, new Float32Array(4).fill(1), 1)).toEqual(['amount'])
    expect(tag.decode(head, new Float32Array(0), 0)).toEqual([])
  })
})

const tokens = (count: number, total = count) => ({ count, tokens: total })

describe('tag gold encoding', () => {
  it('uses the current order when labels are reused across heads', () => {
    const labels = ['a', 'b']
    const encode = () => tagTrain.encodeGold({ kind: 'tag', labels }, ['a'], tokens(1))[0]
    expect(encode()).toBe(0)
    labels.reverse()
    expect(encode()).toBe(1)
  })

  it('maps every label to its index in the head', () => {
    expect([...tagTrain.encodeGold(head, ['to', 'none', 'amount'], tokens(3))]).toEqual([2, 3, 0])
  })

  it('drops labels past count, which belong to tokens cut at input.max', () => {
    expect([...tagTrain.encodeGold(head, ['to', 'none', 'amount'], tokens(2, 3))]).toEqual([2, 3])
  })

  it('reports DATA_LABEL_UNKNOWN for a label outside the head', () => {
    expect(codeOf(() => tagTrain.encodeGold(head, ['to', 'into'], tokens(2)))).toBe('DATA_LABEL_UNKNOWN')
    expect(codeOf(() => tagTrain.encodeGold(head, [1, 2], tokens(2)))).toBe('DATA_LABEL_UNKNOWN')
  })

  it('reports DATA_LABEL_UNKNOWN for a label of a token cut at input.max', () => {
    expect(codeOf(() => tagTrain.encodeGold(head, ['to', 'none', 'into'], tokens(2, 3)))).toBe('DATA_LABEL_UNKNOWN')
  })

  it('reports DATA_ROW_INVALID for gold that is not a label array or has a label count other than the token count', () => {
    expect(codeOf(() => tagTrain.encodeGold(head, 'amount', tokens(1)))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => tagTrain.encodeGold(head, ['amount'], tokens(2)))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => tagTrain.encodeGold(head, ['amount', 'to', 'to'], tokens(2)))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => tagTrain.encodeGold(head, ['amount', 'to', 'to', 'to'], tokens(2, 3)))).toBe('DATA_ROW_INVALID')
  })
})
