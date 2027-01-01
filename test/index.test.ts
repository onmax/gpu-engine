import { describe, expect, expectTypeOf, it } from 'vite-plus/test'
import type {
  EvalDefinition,
  EvalInput,
  Model,
  ModelDefinition,
  ModelInput,
  ModelOutput,
  RetrieveMatch,
  RunCode,
  RunError,
  RunOptions,
  RunResult,
} from '../src/index.ts'
import {
  defineEval,
  defineModel,
  features as f,
  GpuEngineError,
  heads as h,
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

  it('keep head labels as literal types, so they type the result', () => {
    const model = defineModel({ ...tagModel, head: h.pooled({ labels: ['warm', 'cold'] }) })
    expectTypeOf<ModelOutput<typeof model>>().toEqualTypeOf<'warm' | 'cold'>()
    const tagged = defineModel({ ...tagModel, head: h.tag({ labels: ['start', 'none'] }) })
    expectTypeOf<ModelOutput<typeof tagged>>().toEqualTypeOf<('start' | 'none')[]>()
    const values = defineModel({ ...tagModel, head: h.pooled({ outputs: 2 }) })
    expectTypeOf<ModelOutput<typeof values>>().toEqualTypeOf<number[]>()
  })

  it('take one options object, never a positional argument', () => {
    // @ts-expect-error a size is an option, not a positional argument
    l.embed(16)
    // @ts-expect-error a dense layer names its activation
    l.dense({ size: 16 })
    // @ts-expect-error a flag row names its flag
    f.flag('unit')
    // @ts-expect-error a pooled head takes labels or outputs, not both
    h.pooled({ labels: ['a', 'b'], outputs: 2 })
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

  it('types the result as the head output when there is no decode', () => {
    expectTypeOf(defineEval(model, evaluation)).toEqualTypeOf<EvalDefinition<Tags, string, Tags>>()
  })

  it('infers the raw head output, the input and the result from the model and decode, with no type arguments', () => {
    const decoded = defineEval(model, {
      ...evaluation,
      decode: (raw, input) => ({ first: raw[0], input }),
      metric: (pred, gold) => (pred.first === gold.first ? 1 : 0),
      baselines: { rules: (input) => ({ first: 'none' as const, input }) },
    })
    type Result = { first: 'start' | 'inside' | 'none' | undefined; input: string }
    expectTypeOf(decoded).toEqualTypeOf<EvalDefinition<Result, string, Tags>>()
  })

  it('types the input with the flag names a model declares', () => {
    const flagged = defineModel({
      ...tagModel,
      input: f.tokens({ max: 64, rows: [f.shape(), f.flag({ name: 'unit' })] }),
    })
    expectTypeOf<EvalInput<typeof flagged>>().toEqualTypeOf<
      string | { readonly text: string; readonly flags?: Readonly<Partial<Record<'unit', readonly boolean[]>>> }
    >()
    expectTypeOf<EvalInput<typeof model>>().toEqualTypeOf<string>()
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

const lookupModel = defineModel({ ...tagModel, name: 'lookup', head: { kind: 'retrieve', size: 8 } })
const valuesModel = defineModel({ ...tagModel, name: 'values', head: { kind: 'pooled', outputs: 2 } })
type Lookup = Model<typeof lookupModel, 'open'>

/** Calls the types allow and forbid. Never run: only typechecked. */
async function limitedCalls(lookup: Lookup, untyped: Model, options?: RunOptions) {
  expectTypeOf(await lookup.run('x', { limit: 3 })).toEqualTypeOf<RunResult<RetrieveMatch<'open'>[]>>()
  expectTypeOf(await lookup.run('x', options)).toEqualTypeOf<RunResult<RetrieveMatch<'open'>[]>>()
  expectTypeOf(await untyped.run('x', { limit: 3 })).toEqualTypeOf(await untyped.run('x'))
  // @ts-expect-error a limit is a number
  await lookup.run('x', { limit: '3' })
  // @ts-expect-error the options are an object
  await lookup.run('x', 3)
}

async function forbiddenCalls(tag: Model<typeof tagModel>, values: Model<typeof valuesModel>) {
  // @ts-expect-error a tag head has no ranking to limit
  await tag.run('x', { limit: 3 })
  // @ts-expect-error a pooled head has no ranking to limit
  await values.run('x', { limit: 3 })
}

/** `Model` as it was before `run` took options, so a type that worked with it still has to. */
interface ModelBefore<D extends ModelDefinition = ModelDefinition, Id extends string = string> extends Omit<
  Model<D, Id>,
  'run'
> {
  run(input: ModelInput): Promise<RunResult<ModelOutput<D, Id>>>
}

/** Every model goes where the old one went and back, also while the definition is still a type parameter. */
function swap<D extends ModelDefinition, Id extends string>(now: Model<D, Id>, before: ModelBefore<D, Id>) {
  const older: ModelBefore<D, Id> = now
  const newer: Model<D, Id> = before
  return [older, newer]
}

/** Callers written before the options, which store `run` or pass it on. Never run: only typechecked. */
async function oldCallers<D extends ModelDefinition>(
  lookup: Lookup['run'],
  tag: Model<typeof tagModel>['run'],
  values: Model<typeof valuesModel>['run'],
  untyped: Model['run'],
  generic: Model<D>['run'],
) {
  const inputs = ['x', 'y']
  expectTypeOf(await lookup('x')).toEqualTypeOf<RunResult<RetrieveMatch<'open'>[]>>()
  const typed: (input: ModelInput) => Promise<RunResult<RetrieveMatch<'open'>[]>> = lookup
  expectTypeOf(await typed('x')).toEqualTypeOf(await lookup('x'))
  expectTypeOf(await Promise.all(inputs.map(lookup))).toEqualTypeOf<RunResult<RetrieveMatch<'open'>[]>[]>()
  expectTypeOf(await Promise.all(inputs.map(tag))).toEqualTypeOf<RunResult<ModelOutput<typeof tagModel>>[]>()
  expectTypeOf(await Promise.all(inputs.map(values))).toEqualTypeOf<RunResult<ModelOutput<typeof valuesModel>>[]>()
  expectTypeOf(await Promise.all(inputs.map(untyped))).toEqualTypeOf<RunResult<ModelOutput<ModelDefinition>>[]>()
  expectTypeOf(await Promise.all(inputs.map(generic))).toEqualTypeOf<RunResult<ModelOutput<D>>[]>()
}

/** A caller that is generic over the definition, where the options type is not resolved yet. */
async function runAny<D extends ModelDefinition>(model: Model<D>) {
  const [error, output] = await model.run('x')
  return error === undefined ? output : undefined
}

describe('Model.run with a limit', () => {
  it('takes `{ limit }` on a retrieve model and on a model of no known definition, and on no other', () => {
    expectTypeOf(limitedCalls).toBeFunction()
    expectTypeOf(forbiddenCalls).toBeFunction()
  })

  it('keeps existing callers: generic code, a mock with one parameter, a run passed to `map`', () => {
    expectTypeOf(runAny).toBeFunction()
    expectTypeOf(swap).toBeFunction()
    expectTypeOf(oldCallers).toBeFunction()
    expectTypeOf<Parameters<Lookup['run']>>().toEqualTypeOf<Parameters<ModelBefore<typeof lookupModel>['run']>>()
    expectTypeOf<Parameters<Model<typeof tagModel>['run']>>().toEqualTypeOf<[input: ModelInput]>()
    expectTypeOf<ReturnType<Lookup['run']>>().toEqualTypeOf<Promise<RunResult<RetrieveMatch<'open'>[]>>>()
    const mock: Pick<Lookup, 'run'> = { run: async (_input: ModelInput) => [undefined, []] }
    expectTypeOf(mock.run).toBeCallableWith('x')
    expectTypeOf<Model<typeof tagModel>['run']>().toExtend<(input: string, index: number) => Promise<unknown>>()
    expectTypeOf<Lookup['run']>().toExtend<(input: string, index: number) => Promise<unknown>>()
  })
})

describe('RunError', () => {
  it('carries a run code only: the weights file codes and RUN_*', () => {
    expectTypeOf<RunError['code']>().toEqualTypeOf<RunCode>()
    expectTypeOf<RunCode>().toEqualTypeOf<
      | 'WEIGHTS_FORMAT_INVALID'
      | 'WEIGHTS_VERSION_UNSUPPORTED'
      | 'WEIGHTS_DEFINITION_MISMATCH'
      | 'RUN_BACKEND_UNAVAILABLE'
      | 'RUN_GPU_FAILED'
      | 'RUN_INPUT_INVALID'
      | 'RUN_OUTPUT_NONFINITE'
      | 'RUN_FAILED'
      | 'RUN_MODEL_DESTROYED'
      | 'RUN_HEAD_MISSING'
      | 'RUN_TABLE_MISSING'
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
