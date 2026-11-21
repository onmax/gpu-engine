import { describe, expect, expectTypeOf, it } from 'vite-plus/test'
import type {
  EvalDefinition,
  Model,
  ModelDefinition,
  ModelInput,
  ModelOutput,
  RetrieveMatch,
  RunResult,
} from '../src/index.ts'
import {
  defineEval,
  defineModel,
  features as f,
  GpuEngineError,
  int6,
  layers as l,
  loadModel,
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

  it('infers a ranking of the table rows for a retrieve head', () => {
    const model = defineModel({ ...tagModel, name: 'lookup', head: { kind: 'retrieve', size: 8 } })
    expectTypeOf<ModelOutput<typeof model>>().toEqualTypeOf<RetrieveMatch[]>()
    expectTypeOf<ModelOutput<typeof model, 'open' | 'close'>>().toEqualTypeOf<RetrieveMatch<'open' | 'close'>[]>()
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
      net: [l.embed(20), l.conv({ taps: 3 }), l.biScan(20), l.dense(20, 'relu')],
      quant: int6({ qatFrom: 0.7 }),
    }
    expect(built).toEqual(tagModel)
    expect(f.flag('unit')).toEqual({ kind: 'flag', name: 'unit' })
    expect(sealed('data/test/*.jsonl')).toEqual({ kind: 'sealed', path: 'data/test/*.jsonl' })
  })
})

describe('defineEval', () => {
  const evaluation = {
    sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: { kind: 'sealed', path: 'data/test/*.jsonl' } },
    data: { seed: 1, minSize: { train: 100, dev: 20, test: 20 } },
    train: { seeds: [1, 2, 3], epochs: 20, batch: 16, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
    metric: (pred: string[], gold: string[]) => (pred.join() === gold.join() ? 1 : 0),
    baselines: { rules: (input: string) => input.split(' ') },
    gate: { floors: 'promoted', noise: 0.05 },
    parity: { tolerance: 1e-3 },
  } as const

  it('returns its argument unchanged', () => {
    expect(defineEval(evaluation)).toBe(evaluation)
  })

  it('infers the output type from the metric', () => {
    expectTypeOf(defineEval(evaluation)).toEqualTypeOf<EvalDefinition<string[]>>()
  })

  it('types the decode step from the raw head output to the result', () => {
    const decoded = defineEval({ ...evaluation, decode: (raw: readonly string[]) => raw.toSorted() })
    expectTypeOf(decoded).toEqualTypeOf<EvalDefinition<string[], string, readonly string[]>>()
  })

  it.each([
    ['train', { ...evaluation.sets, train: 'data/train.jsonl' }],
    ['dev', { ...evaluation.sets, dev: 'bench/dev/*.jsonl' }],
    ['test', { ...evaluation.sets, test: { kind: 'sealed', path: 'bench/test/*.jsonl' } }],
  ] as const)('throws DEFINE_SET_FOLDER when %s is outside its folder', (set, sets) => {
    const define = () => defineEval({ ...evaluation, sets })
    expect(define).toThrow(GpuEngineError)
    expect(define).toThrow(`DEFINE_SET_FOLDER: sets.${set}`)
  })
})

describe('loadModel', () => {
  it('types the model from the definition it is given', () => {
    expectTypeOf(loadModel<typeof tagModel>).returns.resolves.toEqualTypeOf<Model<typeof tagModel>>()
    expectTypeOf<Parameters<Model<typeof tagModel>['run']>>().toEqualTypeOf<[input: ModelInput]>()
    expectTypeOf<Awaited<ReturnType<Model<typeof tagModel>['run']>>>().toEqualTypeOf<
      RunResult<('start' | 'inside' | 'none')[]>
    >()
  })

  it('types a retrieve ranking by the ids of the table it is given', () => {
    const lookup = defineModel({ ...tagModel, name: 'lookup', head: { kind: 'retrieve', size: 8 } })
    const load = () =>
      loadModel(new Uint8Array(), {
        backend: 'cpu',
        definition: lookup,
        table: [
          { id: 'open', text: 'open a file' },
          { id: 'close', text: 'close the window' },
        ],
      })
    expectTypeOf<Awaited<ReturnType<Awaited<ReturnType<typeof load>>['run']>>>().toEqualTypeOf<
      RunResult<RetrieveMatch<'open' | 'close'>[]>
    >()
    const rows: { id: string; text: string }[] = []
    const loose = () => loadModel(new Uint8Array(), { backend: 'cpu', definition: lookup, table: rows })
    expectTypeOf<Awaited<ReturnType<Awaited<ReturnType<typeof loose>>['run']>>>().toEqualTypeOf<
      RunResult<RetrieveMatch[]>
    >()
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
