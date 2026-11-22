import { describe, expect, expectTypeOf, it } from 'vite-plus/test'
import { defineEval, defineModel, features, heads, layers } from '../../src/define.ts'
import { diagnostics, GpuEngineError, type DiagnosticCode } from '../../src/errors.ts'
import type { EvalDefinition, Layer, ModelDefinition } from '../../src/types.ts'

// One flag row: 1 slot, 1 embedding row. embed size 4: 4 + 4 params, dense size 4: 16 + 4, tag 2 x 4 + 2; macs 4 + 16 + 8 = 28.
const base: ModelDefinition = {
  name: 'checks',
  input: { kind: 'tokens', max: 8, rows: [{ kind: 'flag', name: 'on' }] },
  net: [
    { kind: 'embed', size: 4 },
    { kind: 'dense', size: 4, activation: 'tanh' },
  ],
  head: { kind: 'tag', labels: ['a', 'b'] },
  budgets: { brotliBytes: 1000, macsPerToken: 28 },
}

function thrown(define: () => unknown): GpuEngineError {
  try {
    define()
  } catch (error) {
    if (error instanceof GpuEngineError) return error
    throw error
  }
  throw new Error('expected a GpuEngineError')
}

function expectCode(define: () => unknown, code: DiagnosticCode, message: RegExp, fix: string): void {
  const error = thrown(define)
  expect(error.code).toBe(code)
  expect(error.diagnostic.message).toMatch(message)
  expect(error.diagnostic.fix).toBe(diagnostics[code].fix)
  expect(error.diagnostic.fix).toContain(fix)
}

/** Defines `base` with some fields replaced, through JSON so a test can pass values the types forbid. */
function defineWith(fields: Record<string, unknown>): () => ModelDefinition {
  const definition: ModelDefinition = JSON.parse(JSON.stringify({ ...base, ...fields }))
  return () => defineModel(definition)
}

const withNet = (net: readonly unknown[]) => defineWith({ net })
const withHead = (head: unknown) => defineWith({ head })

describe('defineModel', () => {
  it('returns a valid definition unchanged, at exactly its multiply-add budget', () => {
    expect(defineModel(base)).toBe(base)
  })

  it.each([
    ['an empty net', [], /`net` is empty/],
    ['a net that starts with dense', [{ kind: 'dense', size: 4, activation: 'none' }], /net\[0\] is 'dense'/],
    [
      'a second embed',
      [
        { kind: 'embed', size: 4 },
        { kind: 'embed', size: 4 },
      ],
      /net\[1\] is a second 'embed'/,
    ],
  ] satisfies [string, Layer[], RegExp][])('throws DEFINE_NET_ORDER for %s', (_name, net, message) => {
    expectCode(withNet(net), 'DEFINE_NET_ORDER', message, 'Put one `layers.embed({ size })` first')
  })

  it.each([
    ['a zero embed size', [{ kind: 'embed', size: 0 }], /net\[0\] embed has size 0/],
    [
      'a fractional scan size',
      [
        { kind: 'embed', size: 4 },
        { kind: 'biScan', size: 2.5 },
      ],
      /biScan has size 2.5/,
    ],
    [
      'an even tap count',
      [
        { kind: 'embed', size: 4 },
        { kind: 'conv', taps: 2 },
      ],
      /conv has taps 2/,
    ],
    [
      'an unknown activation',
      [
        { kind: 'embed', size: 4 },
        { kind: 'dense', size: 4, activation: 'gelu' },
      ],
      /activation 'gelu'/,
    ],
    ['a layer outside the catalog', [{ kind: 'embed', size: 4 }, { kind: 'attention' }], /kind 'attention'/],
  ] satisfies [string, unknown[], RegExp][])('throws DEFINE_LAYER_SHAPE for %s', (_name, net, message) => {
    expectCode(withNet(net), 'DEFINE_LAYER_SHAPE', message, 'an odd `taps` of at least 1')
  })

  it('throws DEFINE_LAYER_SHAPE for a retrieve head without a positive size', () => {
    expectCode(withHead({ kind: 'retrieve', size: -1 }), 'DEFINE_LAYER_SHAPE', /retrieve head has size -1/, 'sizes')
  })

  it.each([
    ['one label', { kind: 'tag', labels: ['a'] }, /1 labels/],
    ['a repeated label', { kind: 'tag', labels: ['a', 'b', 'a'] }, /labels\[2\] repeats/],
    ['an empty label', { kind: 'tag', labels: ['a', ''] }, /labels\[1\] is not a non-empty string/],
    ['a tag head with outputs', { kind: 'tag', labels: ['a', 'b'], outputs: 2 }, /tag head has `outputs`/],
    ['a pooled head with labels and outputs', { kind: 'pooled', labels: ['a', 'b'], outputs: 2 }, /exactly one/],
    ['a pooled head with neither', { kind: 'pooled' }, /exactly one/],
    ['a pooled head with zero outputs', { kind: 'pooled', outputs: 0 }, /outputs is 0/],
    ['an unknown head kind', { kind: 'span', labels: ['a', 'b'] }, /head.kind is 'span'/],
  ])('throws DEFINE_HEAD_LABELS for %s', (_name, head, message) => {
    expectCode(withHead(head), 'DEFINE_HEAD_LABELS', message, 'two or more distinct `labels`')
  })

  it('throws DEFINE_FEATURE_ROW from the row layout', () => {
    const define = defineWith({ input: { kind: 'tokens', max: 0, rows: base.input.rows } })
    expectCode(define, 'DEFINE_FEATURE_ROW', /max is 0/, '`features.tokens`')
  })

  it.each([
    ['another input kind', { kind: 'chars', max: 8, rows: base.input.rows }, /input.kind is 'chars'/],
    ['no input', null, /input.kind is 'undefined'/],
  ])('throws DEFINE_FEATURE_ROW for %s', (_name, input, message) => {
    expectCode(defineWith({ input }), 'DEFINE_FEATURE_ROW', message, '`features.tokens`')
  })

  it.each([
    ['another kind', { kind: 'int8', qatFrom: 0.5 }, /quant.kind is 'int8'/],
    ['null', null, /quant is null/],
    ['qatFrom NaN', { kind: 'int6', qatFrom: Number.NaN }, /qatFrom is NaN/],
    ['qatFrom below 0', { kind: 'int6', qatFrom: -0.1 }, /qatFrom is -0.1/],
    ['qatFrom above 1', { kind: 'int6', qatFrom: 1.5 }, /qatFrom is 1.5/],
    ['qatFrom as text', { kind: 'int6', qatFrom: '0.5' }, /qatFrom is 0.5/],
  ])('throws DEFINE_QUANT_INVALID for %s', (_name, quant, message) => {
    // Object.assign keeps values JSON cannot carry, such as NaN, and the types allow any field value.
    expectCode(() => defineModel(Object.assign({ ...base }, { quant })), 'DEFINE_QUANT_INVALID', message, 'int6(')
  })

  it('accepts qatFrom 0 and 1', () => {
    for (const qatFrom of [0, 1]) expect(defineModel({ ...base, quant: { kind: 'int6', qatFrom } }).name).toBe('checks')
  })

  it.each([
    ['NaN', Number.NaN],
    ['Infinity', Number.POSITIVE_INFINITY],
    ['0', 0],
    ['a fraction', 1.5],
    ['a negative number', -100],
    ['text', '1000'],
  ])('throws DEFINE_BUDGET_INVALID for a budget that is %s', (_name, value) => {
    for (const key of ['brotliBytes', 'macsPerToken']) {
      const budgets = { ...base.budgets, [key]: value }
      expectCode(
        () => defineModel({ ...base, budgets }),
        'DEFINE_BUDGET_INVALID',
        new RegExp(`budgets.${key} is `),
        'positive integer',
      )
    }
  })

  it('throws DEFINE_BUDGET_EXCEEDED one multiply-add over the budget', () => {
    const define = defineWith({ budgets: { brotliBytes: 1000, macsPerToken: 27 } })
    expectCode(
      define,
      'DEFINE_BUDGET_EXCEEDED',
      /need 28 multiply-adds per token, budgets.macsPerToken is 27/,
      'raise the budget',
    )
  })

  it('throws DEFINE_BUDGET_EXCEEDED when the tensors after the table pack to more than twice the Brotli budget', () => {
    // After the table: embed bias 4, dense 20, tag 10 = 34 values, 26 packed bytes (3 + 15 + 8).
    const atLimit = { ...base, budgets: { brotliBytes: 13, macsPerToken: 28 } }
    expect(defineModel(atLimit)).toBe(atLimit)
    const define = defineWith({ budgets: { brotliBytes: 12, macsPerToken: 28 } })
    expectCode(
      define,
      'DEFINE_BUDGET_EXCEEDED',
      /pack to 26 int6 bytes, more than 2 times budgets.brotliBytes \(12\)/,
      'Shrink a layer',
    )
  })

  it.each([
    ['an empty name', ''],
    ['a name that leaves weights/', '../evil'],
    ['a name with a slash', 'a/b'],
    ['an uppercase name', 'Model'],
    ['a name starting with a digit', '1model'],
    ['a name of 65 characters', `a${'b'.repeat(64)}`],
    ['a name that is not a string', 7],
  ])('throws DEFINE_NAME_INVALID for %s', (_case, name) => {
    expectCode(defineWith({ name }), 'DEFINE_NAME_INVALID', /^name is /, 'lowercase letters, digits and `-`')
  })

  it('accepts a name of 64 characters', () => {
    const name = `a${'b'.repeat(63)}`
    expect(defineModel({ ...base, name }).name).toBe(name)
  })

  it('leaves the embedding table out of the byte check', () => {
    const wide = { ...base, input: { kind: 'tokens', max: 8, rows: [{ kind: 'hash', buckets: 4096, k: 2 }] } } as const
    expect(defineModel({ ...wide, budgets: { brotliBytes: 13, macsPerToken: 40 } }).name).toBe('checks')
  })
})

const validEval = {
  data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
  train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.1, warmup: 0, budgetSeconds: 1 },
  metric: () => 1,
  baselines: {},
  gate: { floors: 'promoted', noise: 0 },
  parity: { tolerance: 1e-3 },
} as const

function defineEvalWith(paths: { train?: string; dev?: string; test?: string; table?: string } = {}) {
  const { train = 'data/train/*.jsonl', dev = 'data/dev/*.jsonl', test = 'data/test/*.jsonl', table } = paths
  return defineEval(base, {
    sets: { train, dev, test: { kind: 'sealed', path: test } },
    ...(table === undefined ? {} : { table }),
    ...validEval,
  })
}

/** `defineEval` on the valid eval with one top-level field replaced by a value the types may forbid. */
function evalWith(field: string, value: unknown): () => unknown {
  const definition: Record<string, unknown> = {
    sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: { kind: 'sealed', path: 'data/test/*.jsonl' } },
    ...validEval,
    [field]: value,
  }
  return () => Reflect.apply(defineEval, undefined, [base, definition])
}

const trainWith = (fields: Record<string, unknown>) => evalWith('train', { ...validEval.train, ...fields })

describe('defineEval', () => {
  it('throws DEFINE_SET_FOLDER with its fix', () => {
    expectCode(
      () => defineEvalWith({ train: 'train.jsonl' }),
      'DEFINE_SET_FOLDER',
      /sets.train is 'train.jsonl'/,
      "sealed('data/test/*.jsonl')",
    )
  })

  it('accepts set paths inside their folders and a table outside them', () => {
    expect(defineEvalWith({ table: 'data/table.jsonl' }).table).toBe('data/table.jsonl')
    expect(defineEvalWith({ table: './table.jsonl' }).table).toBe('./table.jsonl')
  })

  it.each([
    ['train', { train: 'data/train/../test/*.jsonl' }, /sets.train is 'data\/train\/..\/test\/\*.jsonl'/],
    ['dev', { dev: './data/dev/*.jsonl' }, /sets.dev is '.\/data\/dev\/\*.jsonl'/],
    ['test', { test: 'data/test/./main.jsonl' }, /sets.test is 'data\/test\/.\/main.jsonl'/],
    ['dev', { dev: 'data//dev/*.jsonl' }, /sets.dev is 'data\/\/dev\/\*.jsonl'/],
    ['dev', { dev: 'data/dev/../../data/test/*.jsonl' }, /sets.dev is /],
  ])(
    'throws DEFINE_SET_FOLDER for a %s path that leaves or does not name its folder plainly',
    (_set, paths, message) => {
      expectCode(() => defineEvalWith(paths), 'DEFINE_SET_FOLDER', message, "sealed('data/test/*.jsonl')")
    },
  )

  it.each(['./data/test/main.jsonl', 'data/dev/../test/main.jsonl', 'other/../data/train/table.jsonl'])(
    'throws DEFINE_SET_FOLDER for a table at %s, inside a set folder once normalized',
    (table) => {
      expectCode(() => defineEvalWith({ table }), 'DEFINE_SET_FOLDER', /table is /, "sealed('data/test/*.jsonl')")
    },
  )
})

describe('defineEval option checks', () => {
  it.each([
    ['epochs 0', { epochs: 0 }, /train.epochs is 0/],
    ['fractional epochs', { epochs: 1.5 }, /train.epochs is 1.5/],
    ['no seeds', { seeds: [] }, /train.seeds is \[\]/],
    ['a repeated seed', { seeds: [1, 1] }, /train.seeds\[1\] repeats seed 1/],
    ['a fractional seed', { seeds: [0.5] }, /train.seeds\[0\] is 0.5/],
    ['batch 0', { batch: 0 }, /train.batch is 0/],
    ['a NaN learning rate', { learningRate: Number.NaN }, /train.learningRate is NaN/],
    ['an infinite learning rate', { learningRate: Number.POSITIVE_INFINITY }, /train.learningRate is Infinity/],
    ['warmup 1', { warmup: 1 }, /train.warmup is 1/],
    ['a negative warmup', { warmup: -0.1 }, /train.warmup is -0.1/],
    ['budgetSeconds 0', { budgetSeconds: 0 }, /train.budgetSeconds is 0/],
    ['negatives 0', { negatives: 0 }, /train.negatives is 0/],
    ['fractional negatives', { negatives: 2.5 }, /train.negatives is 2.5/],
  ])('throws DEFINE_TRAIN_INVALID for %s', (_case, fields, message) => {
    expectCode(trainWith(fields), 'DEFINE_TRAIN_INVALID', message, 'budgetSeconds: 40')
  })

  it.each([
    ['a fractional seed', { seed: 1.5, minSize: { train: 1, dev: 1, test: 1 } }, /data.seed is 1.5/],
    ['minSize 0', { seed: 1, minSize: { train: 0, dev: 1, test: 1 } }, /data.minSize.train is 0/],
    ['a missing minSize', { seed: 1, minSize: { train: 1, dev: 1 } }, /data.minSize.test is undefined/],
    [
      'a generator that is not a function',
      { seed: 1, minSize: { train: 1, dev: 1, test: 1 }, generate: { train: 3 } },
      /data.generate.train is 3/,
    ],
  ])('throws DEFINE_DATA_INVALID for %s', (_case, data, message) => {
    expectCode(evalWith('data', data), 'DEFINE_DATA_INVALID', message, 'defineDataset')
  })

  it.each([
    ['a negative noise', { floors: 'promoted', noise: -0.01 }, /gate.noise is -0.01/],
    ['a NaN noise', { floors: 'promoted', noise: Number.NaN }, /gate.noise is NaN/],
    ['an infinite noise', { floors: 'promoted', noise: Number.POSITIVE_INFINITY }, /gate.noise is Infinity/],
    ['another floor rule', { floors: 'fixed', noise: 0 }, /gate.floors is 'fixed'/],
  ])('throws DEFINE_GATE_INVALID for %s', (_case, gate, message) => {
    expectCode(evalWith('gate', gate), 'DEFINE_GATE_INVALID', message, "floors: 'promoted'")
  })

  it.each([
    ['a negative tolerance', { tolerance: -1 }, /parity.tolerance is -1/],
    ['a NaN tolerance', { tolerance: Number.NaN }, /parity.tolerance is NaN/],
    ['no tolerance', {}, /parity.tolerance is undefined/],
    ['a bare number', 0.1, /parity is 0.1, expected \{ tolerance \}/],
  ])('throws DEFINE_PARITY_INVALID for %s', (_case, parity, message) => {
    expectCode(evalWith('parity', parity), 'DEFINE_PARITY_INVALID', message, 'tolerance: 1e-3')
  })

  it.each([
    ['brotliBytes 0', { brotliBytes: 0, files: ['dist/index.mjs'] }, /ship.brotliBytes is 0/],
    ['no files', { brotliBytes: 1000, files: [] }, /ship.files is \[\]/],
    ['an empty path', { brotliBytes: 1000, files: [''] }, /ship.files is/],
  ])('throws DEFINE_SHIP_INVALID for %s', (_case, ship, message) => {
    expectCode(evalWith('ship', ship), 'DEFINE_SHIP_INVALID', message, "files: ['dist/index.mjs']")
  })

  it.each([
    ['metric', 'not a function', /metric is 'not a function'/],
    ['decode', 3, /decode is 3/],
    ['baselines', { rules: 3 }, /baselines.rules is 3/],
    ['baselines', null, /baselines is null/],
  ])('throws DEFINE_EVAL_INVALID for a bad %s', (field, value, message) => {
    expectCode(evalWith(field, value), 'DEFINE_EVAL_INVALID', message, '`baselines` as named functions')
  })

  it('accepts noise and tolerance 0, warmup just below 1 and negatives when given', () => {
    expect(() => trainWith({ warmup: 0.99, negatives: 4 })()).not.toThrow()
    expect(() => evalWith('ship', { brotliBytes: 1, files: ['dist/index.mjs'] })()).not.toThrow()
    expect(() => evalWith('parity', { tolerance: 0 })()).not.toThrow()
  })
})

/** A metric on strings, which a values head's numbers do not fit. */
const onStrings = (pred: readonly string[]) => (pred[0]?.toUpperCase() === 'A' ? 1 : 0)

describe('defineEval types', () => {
  const values = defineModel({
    name: 'values',
    input: features.tokens({ max: 8, rows: [features.shape()] }),
    net: [layers.embed({ size: 4 })],
    head: heads.pooled({ outputs: 2 }),
    budgets: { brotliBytes: 1000, macsPerToken: 1000 },
  })
  const sets = {
    train: 'data/train/*.jsonl',
    dev: 'data/dev/*.jsonl',
    test: { kind: 'sealed', path: 'data/test/*.jsonl' },
  } as const

  it('types the result as the head output without decode, and from decode with it', () => {
    // @ts-expect-error A values head outputs numbers, so without decode a metric on strings does not typecheck.
    defineEval(values, { sets, ...validEval, metric: onStrings, baselines: {} })
    const plain = defineEval(values, { sets, ...validEval, baselines: { none: () => [0, 0] } })
    expectTypeOf(plain.metric).parameter(0).toEqualTypeOf<number[]>()
    const decoded = defineEval(values, {
      sets,
      ...validEval,
      decode: (raw) => (raw[0] ?? 0) > 0,
      metric: (pred, gold) => (pred === gold ? 1 : 0),
      baselines: { none: () => false },
    })
    expectTypeOf(decoded.metric).parameter(0).toEqualTypeOf<boolean>()
  })

  it('accepts an eval already typed with the head output, whose decode is optional', () => {
    const typed: EvalDefinition<number[], string, number[]> = { sets, ...validEval, baselines: {} }
    const accepted = defineEval(values, typed)
    expectTypeOf(accepted.metric).parameter(0).toEqualTypeOf<number[]>()
  })
})
