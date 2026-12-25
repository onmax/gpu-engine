import { describe, expect, it } from 'vite-plus/test'
import type { ModelDefinition } from '../src/index.ts'
import {
  defineEval,
  defineModel,
  features as f,
  GpuEngineError,
  heads as h,
  int6,
  layers as l,
  sealed,
} from '../src/index.ts'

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

  it('rejects a layer outside the catalog', () => {
    // @ts-expect-error `attention` is not in the layer catalog
    expect(() => defineModel({ ...tagModel, net: [{ kind: 'attention', size: 20 }] })).toThrow('DEFINE_NET_ORDER')
  })
})

describe('builders', () => {
  it('build the same plain objects a definition can spell out', () => {
    const built = {
      ...tagModel,
      input: f.tokens({ max: 64, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
      net: [
        l.embed({ size: 20 }),
        l.conv({ taps: 3 }),
        l.biScan({ size: 20 }),
        l.dense({ size: 20, activation: 'relu' }),
      ],
      head: h.tag({ labels: ['start', 'inside', 'none'] }),
      quant: int6({ qatFrom: 0.7 }),
    }
    expect(built).toEqual(tagModel)
    expect(JSON.stringify(built)).toBe(JSON.stringify(tagModel))
    expect(f.flag({ name: 'unit' })).toEqual({ kind: 'flag', name: 'unit' })
    expect(h.pooled({ labels: ['warm', 'cold'] })).toEqual({ kind: 'pooled', labels: ['warm', 'cold'] })
    expect(h.pooled({ outputs: 3 })).toEqual({ kind: 'pooled', outputs: 3 })
    expect(h.retrieve({ size: 8 })).toEqual({ kind: 'retrieve', size: 8 })
    expect(sealed('data/test/*.jsonl')).toEqual({ kind: 'sealed', path: 'data/test/*.jsonl' })
  })

  it('copy only the fields they name, so a stray key never reaches the hashed definition', () => {
    const stray = { size: 4, activation: 'none', label: 'x' } as const
    expect(l.embed(stray)).toEqual({ kind: 'embed', size: 4 })
    expect(l.dense(stray)).toEqual({ kind: 'dense', size: 4, activation: 'none' })
    expect(h.retrieve(stray)).toEqual({ kind: 'retrieve', size: 4 })
  })

  it('leave a pooled head with both or neither form to defineModel', () => {
    const both: { readonly outputs: number } = JSON.parse('{"labels":["a","b"],"outputs":2}')
    expect(() => defineModel({ ...tagModel, head: h.pooled(both) })).toThrow('DEFINE_HEAD_LABELS')
  })
})

describe('defineEval', () => {
  type Tags = ('start' | 'inside' | 'none')[]
  const model = defineModel(tagModel)
  const evaluation = {
    sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
    data: { seed: 1, minSize: { train: 100, dev: 20, test: 20 } },
    train: { seeds: [1, 2, 3], epochs: 20, batch: 16, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
    metric: (pred: readonly string[], gold: readonly string[]) => (pred.join() === gold.join() ? 1 : 0),
    baselines: { rules: (input: string): Tags => input.split(' ').map(() => 'none') },
    gate: { floors: 'promoted', noise: 0.05 },
    parity: { tolerance: 1e-3 },
  } as const

  it('returns its second argument unchanged', () => {
    expect(defineEval(model, evaluation)).toBe(evaluation)
  })

  it('throws DEFINE_EVAL_MODEL for the form without the model', () => {
    // @ts-expect-error the model comes first
    expect(() => defineEval(evaluation)).toThrow(
      'DEFINE_EVAL_MODEL: the first argument of defineEval is not a model definition',
    )
    expect(() => Reflect.apply(defineEval, undefined, [model])).toThrow(
      'DEFINE_EVAL_MODEL: defineEval has no eval definition after the model',
    )
  })

  it.each([
    ['train', { ...evaluation.sets, train: 'data/train.jsonl' }],
    ['dev', { ...evaluation.sets, dev: 'bench/dev/*.jsonl' }],
    ['test', { ...evaluation.sets, test: { kind: 'sealed', path: 'bench/test/*.jsonl' } }],
  ] as const)('throws DEFINE_SET_FOLDER when %s is outside its folder', (set, sets) => {
    const define = () => defineEval(model, { ...evaluation, sets })
    expect(define).toThrow(GpuEngineError)
    expect(define).toThrow(`DEFINE_SET_FOLDER: sets.${set}`)
  })
})
