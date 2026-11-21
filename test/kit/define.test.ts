import { describe, expect, it } from 'vite-plus/test'
import { defineEval, defineModel } from '../../src/define.ts'
import { diagnostics, GpuEngineError, type DiagnosticCode } from '../../src/errors.ts'
import type { Layer, ModelDefinition } from '../../src/types.ts'

// One flag row: 1 slot, 1 embedding row. embed(4) 4 + 4 params, dense(4) 16 + 4, tag 2 x 4 + 2; macs 4 + 16 + 8 = 28.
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
    expectCode(withNet(net), 'DEFINE_NET_ORDER', message, 'Put one `layers.embed(size)` first')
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

  it('leaves the embedding table out of the byte check', () => {
    const wide = { ...base, input: { kind: 'tokens', max: 8, rows: [{ kind: 'hash', buckets: 4096, k: 2 }] } } as const
    expect(defineModel({ ...wide, budgets: { brotliBytes: 13, macsPerToken: 40 } }).name).toBe('checks')
  })
})

function defineEvalOutsideFolder(): unknown {
  return defineEval({
    sets: { train: 'train.jsonl', dev: 'data/dev/*.jsonl', test: { kind: 'sealed', path: 'data/test/*.jsonl' } },
    data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
    train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.1, warmup: 0, budgetSeconds: 1 },
    metric: () => 1,
    baselines: {},
    gate: { floors: 'promoted', noise: 0 },
    parity: { tolerance: 1e-3 },
  })
}

describe('defineEval', () => {
  it('throws DEFINE_SET_FOLDER with its fix', () => {
    expectCode(
      defineEvalOutsideFolder,
      'DEFINE_SET_FOLDER',
      /sets.train is 'train.jsonl'/,
      "sealed('data/test/*.jsonl')",
    )
  })
})
