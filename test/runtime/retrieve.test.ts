import { describe, expect, it } from 'vite-plus/test'
import { scoreRows } from '../../src/heads/retrieve.ts'
import { loadModel, replaceTable } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { plan } from '../../src/kit/plan.ts'
import { runLogits } from '../../src/runtime/load.ts'
import { encodeTable, reencodeTable } from '../../src/runtime/table.ts'
import type { Model, ModelDefinition, RunResult, TableRow } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'
import { retrieveModel, retrieveTask } from '../helpers/retrieve-task.ts'
import { seededWeights, tagModel } from './model.ts'

const first: TableRow = { id: 'open', text: 'open a file' }
const second: TableRow = { id: 'save', text: 'save the document' }
const third: TableRow = { id: 'dark', text: 'toggle dark mode' }
const fourth: TableRow = { id: 'empty', text: '' }
const table: TableRow[] = [first, second, third, fourth]
const modelPlan = plan(retrieveModel)
const { weights, bytes } = seededWeights(retrieveModel, 4)

/** Loads with a table the types forbid, the way plain JavaScript could pass it. */
async function loadUnchecked(file: Uint8Array, options: unknown): Promise<Model> {
  const model: Model = await Reflect.apply(loadModel, undefined, [file, options])
  return model
}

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
})

/** A replaceTable argument the types forbid, the way plain JavaScript could pass it. */
async function replaceUnchecked(model: Model, rows: unknown): Promise<string | undefined> {
  const [error]: RunResult<undefined> = await Reflect.apply(replaceTable, undefined, [model, rows])
  return error?.code
}

const queries = ['open my file', '', 'toggle the dark mode please', 'bako']

/** The rankings of a model loaded fresh with `rows`. */
async function freshAnswers(rows: readonly TableRow[]) {
  const fresh = await loadModel(bytes, { backend: 'cpu', table: rows })
  return Promise.all(queries.map((query) => fresh.run(query)))
}

/** 80 rows, past the 64 from which a ranking uses the radix sort, with every text twice so scores tie. */
const long: TableRow[] = [0, 1].flatMap((copy) =>
  retrieveTask(40).table.map((row) => ({ id: `${row.id}-${copy}`, text: row.text })),
)
const changes: [string, readonly TableRow[], readonly TableRow[]][] = [
  ['the same rows', table, table],
  ['a row added', table, [...table, { id: 'new', text: 'print a page' }]],
  ['a row removed from the front', table, table.slice(1)],
  ['the rows reversed', table, table.toReversed()],
  ['a text changed', table, [first, { id: 'save', text: 'store the document' }, third, fourth]],
  ['an id changed', table, [{ id: 'opened', text: first.text }, second, third, fourth]],
  ['two texts swapped between ids', table, [{ ...first, text: second.text }, { ...second, text: first.text }, third]],
  ['a held text repeated', table, [...table, { id: 'again', text: first.text }]],
  ['a new text repeated', table, [{ id: 'a', text: 'zoom in' }, { id: 'b', text: 'zoom in' }, ...table]],
  ['every row changed', table, table.map((row) => ({ id: row.id, text: `${row.text} now` }))],
  ['one row grown to 80', [first], long],
  ['80 rows cut to one', long, [second]],
  ['tied rows reversed', long, long.toReversed()],
]

describe('replaceTable', () => {
  it.each(changes)('with %s, answers and encodes bitwise like a fresh load', async (_name, before, after) => {
    const model = await loadModel(bytes, { backend: 'cpu', table: before })
    expect(await replaceTable(model, after)).toEqual([undefined, undefined])
    expect(await Promise.all(queries.map((query) => model.run(query)))).toEqual(await freshAnswers(after))
    const updated = reencodeTable(modelPlan, weights, after, encodeTable(modelPlan, weights, before))
    const encoded = encodeTable(modelPlan, weights, after)
    expect(updated).toEqual(encoded)
    expect(new Uint8Array(updated.vectors.buffer)).toEqual(new Uint8Array(encoded.vectors.buffer))
  })

  it('stays equal to a fresh load over 100 replacements in a row', async () => {
    const random = testRandom(5)
    const words = ['open', 'save', 'file', 'dark', 'mode', 'tab', '']
    const word = () => words[Math.floor(random() * words.length)] ?? ''
    const model = await loadModel(bytes, { backend: 'cpu', table })
    for (let round = 0; round < 100; round++) {
      const rows = Array.from({ length: 1 + Math.floor(random() * 90) }, (_, index) => ({
        id: `row-${index}`,
        text: `${word()} ${word()}`,
      }))
      expect(await replaceTable(model, rows)).toEqual([undefined, undefined])
      expect(await Promise.all(queries.map((query) => model.run(query)))).toEqual(await freshAnswers(rows))
    }
  })

  it('encodes only the texts the table does not hold', () => {
    const previous = encodeTable(modelPlan, weights, table)
    // Marked vectors: a row that keeps the mark was copied, any other was encoded.
    const marked = { ...previous, vectors: previous.vectors.map(() => 7) }
    const rows = [fourth, { id: 'new', text: 'print a page' }, { id: 'renamed', text: first.text }, third]
    const { size, vectors } = reencodeTable(modelPlan, weights, rows, marked)
    const copied = rows.map((_, index) => vectors.subarray(index * size, (index + 1) * size).every((v) => v === 7))
    expect(copied).toEqual([true, false, true, true])
  })

  it.each([
    ['no table', undefined],
    ['an empty table', []],
    ['a repeated id', [first, first]],
    ['a row whose text is not a string', [first, { id: 'a', text: 3 }]],
  ])('returns RUN_TABLE_MISSING with %s and keeps the old table', async (_name, rows) => {
    const model = await loadModel(bytes, { backend: 'cpu', table })
    expect(await replaceUnchecked(model, rows)).toBe('RUN_TABLE_MISSING')
    expect(await Promise.all(queries.map((query) => model.run(query)))).toEqual(await freshAnswers(table))
  })

  it('never throws, also when reading a row does', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', table })
    const row = {
      id: 'a',
      get text() {
        throw new Error('unreadable')
      },
    }
    expect(await replaceUnchecked(model, [row])).toBe('RUN_FAILED')
    expect((await model.run('open'))[1]).toHaveLength(table.length)
  })

  it('splits overlapping runs by call order and copies the rows during the call', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', table })
    const rows = [...long]
    const before = Array.from({ length: 25 }, () => model.run('open my file'))
    const replaced = replaceTable(model, rows)
    rows.length = 1
    const after = Array.from({ length: 25 }, () => model.run('open my file'))
    expect(await replaced).toEqual([undefined, undefined])
    const [oldAnswer] = await freshAnswers(table)
    const [newAnswer] = await freshAnswers(long)
    for (const run of before) expect(await run).toEqual(oldAnswer)
    for (const run of after) expect(await run).toEqual(newAnswer)
  })

  it('scores a runLogits called before a replacement against the old table', async () => {
    const model = await loadModel(bytes, { backend: 'cpu', table })
    const [, expected] = await runLogits(model, 'open my file')
    const before = runLogits(model, 'open my file')
    const replaced = replaceTable(model, long)
    const after = runLogits(model, 'open my file')
    expect(await replaced).toEqual([undefined, undefined])
    expect((await before)[1]).toEqual(expected)
    expect((await after)[1]?.logits).toHaveLength(long.length)
  })

  it('returns a code for another head, a failed load and a destroyed model', async () => {
    const tag = await loadModel(seededWeights(tagModel, 2).bytes, { backend: 'cpu' })
    const [headError] = await replaceTable(tag, table)
    expect(headError).toMatchObject({ code: 'RUN_FAILED', message: expect.stringContaining('tag head') })
    expect((await tag.run('3 kg'))[0]).toBeUndefined()
    const failed = await loadModel(new Uint8Array(8), { backend: 'cpu' })
    expect((await replaceTable(failed, table))[0]?.code).toBe('WEIGHTS_FORMAT_INVALID')
    const unloaded = await loadModel(bytes, { backend: 'cpu' })
    expect((await replaceTable(unloaded, table))[0]?.code).toBe('RUN_TABLE_MISSING')
    const model = await loadModel(bytes, { backend: 'cpu', table })
    const replaced = replaceTable(model, long)
    await model.destroy()
    expect(await replaced).toEqual([undefined, undefined])
    expect((await replaceTable(model, table))[0]?.code).toBe('RUN_MODEL_DESTROYED')
  })
})
