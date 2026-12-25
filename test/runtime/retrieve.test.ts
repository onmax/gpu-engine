import { describe, expect, it } from 'vite-plus/test'
import { scoreRows } from '../../src/heads/retrieve.ts'
import { loadModel } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { plan } from '../../src/kit/plan.ts'
import { runLogits } from '../../src/runtime/load.ts'
import { encodeTable } from '../../src/runtime/table.ts'
import type { Model, ModelDefinition, TableRow } from '../../src/types.ts'
import { retrieveModel } from '../helpers/retrieve-task.ts'
import { seededWeights, tagModel } from './model.ts'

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
