import { describe, expect, expectTypeOf, it } from 'vite-plus/test'
import type { EvalDefinition, ModelDefinition, ModelOutput, RunResult } from '../src/index.ts'
import { defineEval, defineModel } from '../src/index.ts'

const tagModel = {
  name: 'my-model',
  input: { kind: 'tokens', max: 64, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 128, k: 2 }] },
  net: [
    { kind: 'embed', size: 20 },
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 20 },
    { kind: 'dense', size: 20, activation: 'relu' },
  ],
  head: { kind: 'tag', labels: ['start', 'inside', 'none'] },
  quant: { kind: 'int6', qatFrom: 0.7 },
  budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
} as const satisfies ModelDefinition

describe('defineModel', () => {
  it('returns its argument unchanged', () => {
    expect(defineModel(tagModel)).toBe(tagModel)
  })

  it('infers tag labels as the result type', () => {
    const model = defineModel(tagModel)
    expectTypeOf<ModelOutput<typeof model>>().toEqualTypeOf<('start' | 'inside' | 'none')[]>()
  })

  it('infers one label for a pooled class head', () => {
    const model = defineModel({ ...tagModel, name: 'colors', head: { kind: 'pooled', labels: ['warm', 'cold'] } })
    expectTypeOf<ModelOutput<typeof model>>().toEqualTypeOf<'warm' | 'cold'>()
  })

  it('infers numbers for a pooled values head', () => {
    const model = defineModel({ ...tagModel, name: 'dates', head: { kind: 'pooled', outputs: 3 } })
    expectTypeOf<ModelOutput<typeof model>>().toEqualTypeOf<number[]>()
  })

  it('rejects a layer outside the catalog', () => {
    // @ts-expect-error `attention` is not in the layer catalog
    defineModel({ ...tagModel, net: [{ kind: 'attention', size: 20 }] })
  })
})

describe('defineEval', () => {
  const evaluation = {
    sets: { train: 'data/train.jsonl', dev: 'bench/dev/*.jsonl', test: { kind: 'sealed', path: 'bench/test/*.jsonl' } },
    metric: (pred: string[], gold: string[]) => (pred.join() === gold.join() ? 1 : 0),
    baselines: { rules: (input: string) => input.split(' ') },
    gate: { floors: 'promoted', noise: 0.05 },
  } as const

  it('returns its argument unchanged', () => {
    expect(defineEval(evaluation)).toBe(evaluation)
  })

  it('infers the output type from the metric', () => {
    expectTypeOf(defineEval(evaluation)).toEqualTypeOf<EvalDefinition<string[]>>()
  })
})

describe('RunResult', () => {
  it('narrows to data when there is no error', () => {
    const result = [undefined, ['start']] as RunResult<string[]>
    const [error, data] = result
    if (error === undefined) expectTypeOf(data).toEqualTypeOf<string[]>()
    else expectTypeOf(data).toEqualTypeOf<undefined>()
  })
})
