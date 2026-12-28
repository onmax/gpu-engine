import { describe, expect, it } from 'vite-plus/test'
import { scoreRows } from '../../src/heads/retrieve.ts'
import { loadModel } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { states } from '../../src/runtime/load.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { encodeTable } from '../../src/runtime/encode-table.ts'
import type { Model, ModelDefinition, RunResult, TableRow } from '../../src/types.ts'
import { retrieveModel } from '../helpers/retrieve-task.ts'
import { seededWeights, tagModel, wideModel } from './model.ts'

const table: TableRow[] = [
  { id: 'open', text: 'open a file' },
  { id: 'save', text: 'save the document' },
  { id: 'dark', text: 'toggle dark mode' },
  { id: 'empty', text: '' },
]
const modelPlan = plan(retrieveModel)
const { weights, bytes } = seededWeights(retrieveModel, 4)

/** Loads with a table the types forbid, the way plain JavaScript could pass it. */
async function loadUnchecked(file: Uint8Array, options: unknown): Promise<Model> {
  const model: Model = await Reflect.apply(loadModel, undefined, [file, options])
  return model
}

/** `run` with a second argument the types forbid. */
async function runUnchecked(model: Model, input: string, options: unknown): Promise<RunResult<unknown>> {
  const result: RunResult<unknown> = await Reflect.apply(Reflect.get(model, 'run'), undefined, [input, options])
  return result
}

/** Options whose `limit` throws `value` when read. */
const throwing = (value: unknown) => ({
  get limit() {
    throw value
  },
})

describe('run with a limit', () => {
  const words = ['open', 'save', 'file', 'dark', 'mode', 'tab', 'zoom', 'print']
  const many: TableRow[] = Array.from({ length: 1500 }, (_, row) => ({
    id: `row-${row}`,
    // Texts repeat, so many rows tie.
    text: `${words[row % 8]} ${words[(row >> 3) % 8]} ${words[(row >> 6) % 8]}`,
  }))

  it('does not retain an in-flight ranking when auto falls back to CPU after destroy', async () => {
    const definition = { ...wideModel, head: retrieveModel.head }
    const gpu = { requestAdapter: () => Promise.resolve(null) }
    const model = await loadUnchecked(seededWeights(definition).bytes, { backend: 'auto', definition, table, gpu })
    const state = states.get(model)
    if (!state?.ok || !state.runner.open) throw new Error('expected a deferred adapter request')
    const pending = runUnchecked(model, 'a '.repeat(256), { limit: 1 })
    expect(state.runner.opening).toBeDefined()
    await model.destroy()
    expect((await pending)[0]).toBeUndefined()
    expect(state.ranking).toBeUndefined()
  })

  it('isolates repeated CPU results and respects a changed limit, input or destroyed model', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table: many })
    const [, full] = await model.run('open')
    const [, other] = await model.run('file')
    const [, first] = await model.run('open', { limit: 3 })
    if (!first || !full || !other) throw new Error('expected a ranking')
    expect(other[0]).not.toEqual(full[0])
    Object.assign(first[0]!, { id: 'changed', score: -42 })
    first.length = 0
    const [, next] = await model.run('open', { limit: 3 })
    expect(next).toEqual(full.slice(0, 3))
    expect(await model.run('open', { limit: 1 })).toEqual([undefined, full.slice(0, 1)])
    expect(await model.run('file', { limit: 1 })).toEqual([undefined, other.slice(0, 1)])
    await model.destroy()
    expect((await model.run('file', { limit: 1 }))[0]).toBeDefined()
  })

  it('returns the first entries of the ranking without a limit, and every row above the row count', async () => {
    for (const rows of [table, many.slice(0, 100), many]) {
      const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table: rows })
      for (const input of ['open my file', '', 'dark mode']) {
        const [error, full] = await model.run(input)
        if (error) throw new Error(error.code)
        expect(full).toHaveLength(rows.length)
        for (const limit of [1, 3, 10, rows.length - 1, rows.length, rows.length + 1]) {
          expect(await model.run(input, { limit })).toEqual([undefined, full.slice(0, limit)])
        }
      }
    }
  })

  it('gives 100 overlapping runs, each with its own limit, the result each gets alone', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table: many })
    const runs = Array.from({ length: 100 }, (_, k) => ({ input: `${words[k % 8]} ${words[k % 5]}`, limit: 1 + k * 7 }))
    const together = await Promise.all(runs.map(({ input, limit }) => model.run(input, { limit })))
    for (const [k, { input, limit }] of runs.entries()) {
      expect(together[k]).toEqual([undefined, (await model.run(input))[1]?.slice(0, limit)])
    }
  })

  it.each([0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, '3', null, true, 3n, [3]])(
    'returns RUN_INPUT_INVALID for the limit %s and never throws',
    async (limit) => {
      const model = await loadModel(bytes, { backend: 'cpu', table })
      const [error, data] = await runUnchecked(model, 'open', { limit })
      expect(data).toBeUndefined()
      expect(error?.code).toBe('RUN_INPUT_INVALID')
      expect(error?.message).toMatch(/^limit is .+, expected a positive integer$/u)
    },
  )

  it('returns RUN_INPUT_INVALID for a limit that throws when read, whatever it throws', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', table })
    const revoked = Proxy.revocable([], {})
    revoked.revoke()
    for (const options of [
      throwing(new Error('unreadable')),
      throwing(Object.create(null)),
      throwing(revoked.proxy),
      revoked.proxy,
      { limit: revoked.proxy },
      { limit: Symbol('limit') },
    ]) {
      const [error, data] = await runUnchecked(model, 'open', options)
      expect(data).toBeUndefined()
      expect(error?.code).toBe('RUN_INPUT_INVALID')
    }
  })

  it('declares one parameter, as before the limit', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', table })
    expect(Reflect.get(model, 'run')).toHaveLength(1)
  })

  it('gives a stored `run` and one passed to `map` the results of plain calls', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table })
    const inputs = ['open', 'dark mode', '']
    const plain = await Promise.all(inputs.map((input) => model.run(input)))
    const stored: (input: string) => Promise<RunResult<unknown>> = Reflect.get(model, 'run')
    expect(await Promise.all(inputs.map(stored))).toEqual(plain)
  })

  it('ranks every row without a limit: an undefined one, no key, or the index `map` passes', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table })
    const full = await model.run('open')
    for (const options of [undefined, {}, { limit: undefined }, null, 1]) {
      expect(await runUnchecked(model, 'open', options)).toEqual(full)
    }
  })

  it('returns RUN_INPUT_INVALID for a limit on a tag and a pooled head', async () => {
    const pooled = seededWeights({ ...tagModel, head: { kind: 'pooled', labels: ['a', 'b'] } }, 2)
    for (const [kind, file] of [
      ['tag', seededWeights(tagModel, 2).bytes],
      ['pooled', pooled.bytes],
    ] as const) {
      const model = await loadModel(file, { backend: 'cpu' })
      const [error] = await model.run('3 kg', { limit: 1 })
      expect(error?.code).toBe('RUN_INPUT_INVALID')
      expect(error?.message).toContain(`a ${kind} head`)
      expect((await model.run('3 kg', { limit: undefined }))[0]).toBeUndefined()
    }
  })

  it('keeps the load error and RUN_MODEL_DESTROYED ahead of a bad limit', async () => {
    const failed = await loadModel(bytes, { backend: 'cpu' })
    expect((await failed.run('open', { limit: 0 }))[0]?.code).toBe('RUN_TABLE_MISSING')
    const model = await loadModel(bytes, { backend: 'cpu', table })
    await model.destroy()
    expect((await model.run('open', { limit: 0 }))[0]?.code).toBe('RUN_MODEL_DESTROYED')
  })

  it.each([
    ['-Infinity', 1e20, -1e20, 1],
    ['NaN', 1e30, 0, 1e20],
  ])('returns the same RUN_OUTPUT_NONFINITE as without a limit when a score is %s', async (name, query, low, scale) => {
    // One weight for each channel, so a score is the product of two of them: only the row 'low' is sure to overflow.
    const definition = {
      name: 'overflow',
      input: { kind: 'tokens', max: 4, rows: [{ kind: 'hash', buckets: 64, k: 1 }] },
      net: [{ kind: 'embed', size: 1 }],
      head: { kind: 'retrieve', size: 1 },
      budgets: { brotliBytes: 5_000, macsPerToken: 100 },
    } as const satisfies ModelDefinition
    const overflow = plan(definition)
    const values = new Float32Array(overflow.size)
    const [embed, head] = overflow.ops
    const row = (text: string) => featurize(definition.input, text).rows[0] ?? -1
    expect(new Set(['query', 'high', 'low'].map(row)).size).toBe(3)
    const at = embed?.tensors[0]?.offset ?? 0
    values[at + row('query')] = query
    values[at + row('high')] = 1 / scale
    values[at + row('low')] = low
    values[head?.tensors[0]?.offset ?? 0] = scale
    const model = await loadModel(encode(toWeightsFile(overflow, values)), {
      backend: 'cpu',
      definition,
      table: [
        { id: 'high', text: 'high' },
        { id: 'low', text: 'low' },
      ],
    })
    const [, raw] = await runLogits(model, 'query')
    expect(String(raw?.logits[1])).toBe(name)
    const [error, data] = await model.run('query', { limit: 1 })
    expect(data).toBeUndefined()
    expect(error?.code).toBe('RUN_OUTPUT_NONFINITE')
    expect([error, data]).toEqual(await model.run('query'))
  })
})

describe('loadModel with a retrieve head', () => {
  it.each([
    ['no table', undefined],
    ['an empty table', []],
    ['a row without an id', [{ id: '', text: 'x' }]],
    ['a row whose text is not a string', [{ id: 'a', text: 3 }]],
    [
      'a repeated id',
      [
        { id: 'a', text: 'x' },
        { id: 'a', text: 'y' },
      ],
    ],
  ])('returns RUN_TABLE_MISSING from every run with %s, and inspect names it', async (_name, rows) => {
    const model = await loadUnchecked(bytes, rows === undefined ? { backend: 'cpu' } : { backend: 'cpu', table: rows })
    const [error, data] = await model.run('open a file')
    expect(data).toBeUndefined()
    expect(error?.code).toBe('RUN_TABLE_MISSING')
    expect(error?.fix).toContain('table')
    expect(model.inspect().reason).toContain('RUN_TABLE_MISSING')
  })

  it('ranks every table row, highest score first, and runLogits returns the scores in table order', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table })
    for (const input of ['open my file', '', 'toggle the dark mode please', 'x '.repeat(20)]) {
      const [error, ranking] = await model.run(input)
      if (error) throw new Error(`${error.code}: ${error.message}`)
      const [logitsError, raw] = await runLogits(model, input)
      if (logitsError) throw new Error(logitsError.code)
      const rows = featurize(modelPlan.definition.input, input)
      const query = forward(modelPlan, weights, rows.rows, rows.count)
      const encoded = encodeTable(modelPlan, weights, table)
      // The CPU runtime and the trainer's forward pass agree bitwise, on the query and on every row.
      expect(raw.logits).toEqual(scoreRows(query, encoded.vectors, table.length, modelPlan.outWidth))
      expect(ranking.map((match) => match.id).toSorted()).toEqual(table.map((row) => row.id).toSorted())
      for (let k = 1; k < ranking.length; k++) {
        expect(ranking[k - 1]?.score ?? 0).toBeGreaterThanOrEqual(ranking[k]?.score ?? 0)
      }
      for (const match of ranking) {
        expect(match.score).toBe(raw.logits[table.findIndex((row) => row.id === match.id)])
      }
    }
  })

  it('encodes each row with the one forward pass', () => {
    const encoded = encodeTable(modelPlan, weights, table)
    for (const [index, row] of table.entries()) {
      const rows = featurize(modelPlan.definition.input, row.text)
      expect(encoded.vectors.subarray(index * 16, index * 16 + 16)).toEqual(
        forward(modelPlan, weights, rows.rows, rows.count),
      )
    }
  })

  it.each<[string, ModelDefinition]>([
    ['the synthetic model', retrieveModel],
    [
      'every layer kind',
      {
        ...retrieveModel,
        net: [
          { kind: 'embed', size: 24 },
          { kind: 'conv', taps: 3 },
          { kind: 'biScan', size: 8 },
          { kind: 'dense', size: 5, activation: 'relu' },
        ],
        head: { kind: 'retrieve', size: 7 },
      },
    ],
    ['a huge input.max', { ...retrieveModel, input: { ...retrieveModel.input, max: 1_000_000_000 } }],
  ])('encodes a long, empty or Unicode row as if it were alone, with %s', (_name, definition) => {
    const long = plan(definition)
    const seeded = seededWeights(definition, 9).weights
    const texts = [
      'one two three',
      'word '.repeat(500),
      '',
      '東京 é 😀',
      '\ud800 x \udc00',
      '  ',
      'a',
      'x1.'.repeat(90),
      '',
    ]
    const rows = texts.map((text, index) => ({ id: `r${index}`, text }))
    const encoded = encodeTable(long, seeded, rows)
    const alone = texts.flatMap((text) => {
      const { rows: features, count } = featurize(long.definition.input, text)
      return Array.from(forward(long, seeded, features, count))
    })
    expect(encoded.vectors).toEqual(Float32Array.from(alone))
    // The next table must not write over the vectors of the last one.
    const kept = encoded.vectors.slice()
    encodeTable(long, seeded, rows.toReversed())
    expect(encoded.vectors).toEqual(kept)
  })

  it('returns the load error rather than the table error for bad weights', async () => {
    const model = await loadModel(new Uint8Array(8), { backend: 'cpu' })
    expect((await model.run('x'))[0]?.code).toBe('WEIGHTS_FORMAT_INVALID')
  })

  it('other heads ignore the table', async () => {
    const tag = seededWeights(tagModel, 2)
    const model = await loadModel(tag.bytes, { backend: 'cpu', table: [] })
    const [error] = await model.run('3 kg')
    expect(error).toBeUndefined()
  })

  it.each<[string, () => TableRow[]]>([
    ['0% duplicates', () => Array.from({ length: 200 }, (_, i) => ({ id: `u-${i}`, text: `unique item ${i}` }))],
    ['50% duplicates', () => Array.from({ length: 200 }, (_, i) => ({ id: `d50-${i}`, text: `half item ${i % 100}` }))],
    ['90% duplicates', () => Array.from({ length: 200 }, (_, i) => ({ id: `d90-${i}`, text: `dense item ${i % 20}` }))],
    [
      'adjacent duplicates under probe threshold',
      () =>
        Array.from({ length: 30 }, (_, i) => ({
          id: `adj-${i}`,
          text: i < 10 ? '' : `group ${Math.floor(i / 5)}`,
        })),
    ],
  ])('matches fresh per-row encoding bit-for-bit (Object.is) on %s', async (_name, makeRows) => {
    const rows = makeRows()
    const size = modelPlan.outWidth
    const encoded = encodeTable(modelPlan, weights, rows)
    const fresh = new Float32Array(rows.length * size)
    for (let i = 0; i < rows.length; i++) {
      const features = featurize(modelPlan.definition.input, rows[i]!.text)
      const vec = forward(modelPlan, weights, features.rows, features.count)
      fresh.set(vec.subarray(0, size), i * size)
    }
    for (let i = 0; i < fresh.length; i++) {
      expect(Object.is(encoded.vectors[i], fresh[i])).toBe(true)
    }
    const model = await loadModel(bytes, { backend: 'cpu', definition: retrieveModel, table: rows })
    for (const input of ['half item 7', 'dense item 3', 'group 4', '']) {
      const [logitsError, raw] = await runLogits(model, input)
      if (logitsError) throw new Error(logitsError.code)
      const qFeatures = featurize(modelPlan.definition.input, input)
      const query = forward(modelPlan, weights, qFeatures.rows, qFeatures.count)
      const expectedScores = scoreRows(query, fresh, rows.length, size)
      for (let i = 0; i < expectedScores.length; i++) {
        expect(Object.is(raw.logits[i], expectedScores[i])).toBe(true)
      }
      const [runError, ranking] = await model.run(input)
      if (runError) throw new Error(runError.code)
      const expectedRanking = rows
        .map((row, index) => ({ id: row.id, score: expectedScores[index]! }))
        .toSorted((a, b) => b.score - a.score)
      expect(ranking).toEqual(expectedRanking)
    }
  })

  it('rejects sparse, null and throwing-getter rows in checkTable with exact errors', async () => {
    const sparse: unknown[] = []
    sparse.length = 2
    sparse[0] = { id: 'ok', text: 'a' }
    const mSparse = await loadUnchecked(bytes, { backend: 'cpu', table: sparse })
    const [sparseErr] = await mSparse.run('a')
    expect(sparseErr?.code).toBe('RUN_TABLE_MISSING')
    expect(sparseErr?.message).toContain('table[1]')

    const mNull = await loadUnchecked(bytes, { backend: 'cpu', table: [null] })
    const [nullErr] = await mNull.run('a')
    expect(nullErr?.code).toBe('RUN_TABLE_MISSING')
    expect(nullErr?.message).toContain('table[0]')

    const mThrow = await loadUnchecked(bytes, {
      backend: 'cpu',
      table: [
        {
          get id() {
            throw new Error('boom')
          },
          text: 'a',
        },
      ],
    })
    const [throwErr] = await mThrow.run('a')
    expect(throwErr?.code).toBe('RUN_FAILED')
    expect(throwErr?.message).toContain('boom')
  })
})
