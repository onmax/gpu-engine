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

describe('tag gold encoding', () => {
  it('maps every label to its index in the head', () => {
    expect([...tagTrain.encodeGold(head, ['to', 'none', 'amount'], 3)]).toEqual([2, 3, 0])
  })

  it('drops labels past n, which belong to tokens cut at input.max', () => {
    expect([...tagTrain.encodeGold(head, ['to', 'none', 'amount'], 2)]).toEqual([2, 3])
  })

  it('reports DATA_LABEL_UNKNOWN for a label outside the head', () => {
    expect(codeOf(() => tagTrain.encodeGold(head, ['to', 'into'], 2))).toBe('DATA_LABEL_UNKNOWN')
    expect(codeOf(() => tagTrain.encodeGold(head, [1, 2], 2))).toBe('DATA_LABEL_UNKNOWN')
  })

  it('reports DATA_ROW_INVALID for gold that is not a label array or has too few labels', () => {
    expect(codeOf(() => tagTrain.encodeGold(head, 'amount', 1))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => tagTrain.encodeGold(head, ['amount'], 2))).toBe('DATA_ROW_INVALID')
  })
})
