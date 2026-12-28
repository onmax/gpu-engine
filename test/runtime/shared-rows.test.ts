// Rows shared between live retrieve models (SPEC.md section 9). Reuse is proved by the texts a load featurizes, never
// by time. Every table has texts of its own, so no test takes rows of another.

import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { plan } from '../../src/kit/plan.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { shareTable } from '../../src/runtime/shared-rows.ts'
import { checkTable } from '../../src/runtime/table.ts'
import { encodeTable } from '../../src/runtime/encode-table.ts'
import type { Model, ModelDefinition, TableRow } from '../../src/types.ts'
import { retrieveModel } from '../helpers/retrieve-task.ts'
import { seededWeights } from './model.ts'

const featurized = vi.hoisted((): unknown[] => [])
/** A text that fails the first encode that reaches it. */
const failing = vi.hoisted((): { text?: string } => ({}))
vi.mock('../../src/kit/featurize.ts', async (importActual) => {
  const actual = await importActual<typeof import('../../src/kit/featurize.ts')>()
  return {
    ...actual,
    featurize: (...args: Parameters<typeof actual.featurize>) => {
      featurized.push(args[1])
      if (args[1] === failing.text) {
        delete failing.text
        throw new RangeError('no memory')
      }
      return actual.featurize(...args)
    },
  }
})

setFlagsFromString('--expose-gc')
const gc: unknown = runInNewContext('gc')

/** Collects garbage in tasks of its own: a WeakRef read or made in a task keeps its target until the task ends. */
async function collectGarbage(): Promise<void> {
  if (typeof gc !== 'function') throw new Error('gc is not exposed')
  for (let k = 0; k < 3; k++) {
    await new Promise((resolve) => setImmediate(resolve))
    gc()
  }
}

/** Makes every encode yield about every 256 UTF-16 units of text, on any machine. */
function yieldOften(): void {
  let now = 0
  vi.spyOn(performance, 'now').mockImplementation(() => (now += 5))
}

/** Runs tasks until `rows` texts are featurized, and checks that the encode is still going. */
async function reach(rows: number, of: number): Promise<void> {
  while (featurized.length < rows) await new Promise((resolve) => setImmediate(resolve))
  expect(featurized.length).toBeLessThan(of)
}

const ignore = () => undefined
const deadPort = { addEventListener: ignore, start: ignore, postMessage: ignore, close: ignore }

/** After `lose(n)`, the next `n` channels never deliver their message, as in a request that was cancelled. */
function losableMessages() {
  const Native = MessageChannel
  let losing = 0
  let lost = 0
  const channel = function channel() {
    if (losing === 0) return new Native()
    losing--
    lost++
    return { port1: deadPort, port2: deadPort }
  }
  vi.stubGlobal('MessageChannel', channel)
  return {
    lose: (count: number) => {
      losing = count
    },
    lost: () => lost,
  }
}

/** The result of `work` and the texts it featurized. */
async function counted<T>(work: () => T | Promise<T>): Promise<{ readonly result: T; readonly texts: unknown[] }> {
  featurized.length = 0
  const result = await work()
  return { result, texts: featurized.splice(0) }
}

const file = seededWeights(retrieveModel, 4)
/** Loads a table and drops the model; keeps only weak references to what the load shared. */
async function loadAndDrop(table: readonly TableRow[]): Promise<WeakRef<object>[]> {
  await load(table)
  const { rows } = await shareTable(plan(retrieveModel), file.weights.slice(), checkTable(table))
  return [new WeakRef(rows), new WeakRef(rows.vectors), new WeakRef(rows.texts)]
}

/** Starts an encode and keeps only a weak reference to its weights. */
function abandon(table: readonly TableRow[]): WeakRef<object> {
  const weights = file.weights.slice()
  void shareTable(plan(retrieveModel), weights, checkTable(table))
  return new WeakRef(weights)
}

const alive = (refs: readonly WeakRef<object>[]) => refs.filter((ref) => ref.deref() !== undefined).length

const queries = ['open my file', '', 'word 3 of the table', '東京 é']

function tableOf(name: string, rows = 40): TableRow[] {
  return Array.from({ length: rows }, (_, row) => ({ id: `id-${row}`, text: `${name} word ${row}` }))
}

const added = (text: string): TableRow => ({ id: 'added', text })

const load = (table: readonly TableRow[], bytes = file.bytes) => loadModel(bytes, { backend: 'cpu', table })

const bits = (values: Float32Array) => new Uint32Array(values.buffer, values.byteOffset, values.length)

/** Checks the model's scores and rankings, bit by bit, against vectors encoded from scratch by a lone encoder. */
async function expectFresh(
  model: Model,
  table: readonly TableRow[],
  weights = file.weights,
  definition: ModelDefinition = retrieveModel,
): Promise<void> {
  const modelPlan = plan(definition)
  const size = modelPlan.outWidth
  const { vectors } = encodeTable(modelPlan, weights, table)
  for (const input of queries) {
    const query = encodeTable(modelPlan, weights, [{ id: 'query', text: input }]).vectors
    const scores = Float32Array.from(table, (_, row) => {
      let score = 0
      for (let i = 0; i < size; i++) score += (query[i] ?? 0) * (vectors[row * size + i] ?? 0)
      return score
    })
    const [error, raw] = await runLogits(model, input)
    if (error) throw new Error(error.message)
    expect(bits(raw.logits)).toEqual(bits(scores))
    const [runError, ranking] = await model.run(input)
    if (runError) throw new Error(runError.message)
    const expected = table
      .map((row, index) => ({ id: row.id, score: scores[index] ?? 0 }))
      .toSorted((a, b) => b.score - a.score)
    expect(ranking).toEqual(expected)
  }
}

describe('rows shared between live models', () => {
  it('encodes nothing for the same texts, also under other ids, and ranks with its own ids', async () => {
    const table = tableOf('same')
    const first = await counted(() => load(table))
    expect(first.texts).toEqual(table.map((row) => row.text))
    const again: TableRow[] = JSON.parse(JSON.stringify(table))
    const renamed = table.map((row, index) => ({ id: `other-${index}`, text: row.text }))
    for (const next of [again, renamed]) {
      const { result, texts } = await counted(() => load(next))
      expect(texts).toEqual([])
      await expectFresh(result, next)
    }
    await expectFresh(first.result, table)
  })

  it.each<[string, (base: TableRow[]) => TableRow[], string[]]>([
    ['one row changed', (base) => base.with(20, added('changed text')), ['changed text']],
    ['a row inserted first', (base) => [added('at the start'), ...base], ['at the start']],
    ['a row inserted in the middle', (base) => base.toSpliced(20, 0, added('in between')), ['in between']],
    ['a row appended', (base) => [...base, added('at the end')], ['at the end']],
    ['a row removed', (base) => base.toSpliced(7, 1), []],
    ['the first rows alone', (base) => base.slice(0, 10), []],
    ['a row moved forward', (base) => base.slice(1).toSpliced(18, 0, base[0]!), []],
    ['a row moved back', (base) => base.toSpliced(25, 1).toSpliced(7, 0, base[25]!), []],
    ['a row moved halfway', (base) => base.slice(1).toSpliced(19, 0, base[0]!), []],
    ['a neighboring text repeated', (base) => base.with(7, added(base[8]!.text)), []],
    ['the rows reversed', (base) => base.toReversed(), []],
    ['texts repeated', (base) => [...base, ...base.map((row, index) => ({ id: `twin-${index}`, text: row.text }))], []],
    ['a new text twice', (base) => [...base, added('new'), { id: 'twin', text: 'new' }], ['new']],
    [
      'reversed rows between new ones',
      (base) => [added('a new head'), ...base.toReversed(), { id: 'tail', text: 'a new tail' }],
      ['a new head', 'a new tail'],
    ],
  ])('encodes only the new texts with %s', async (name, change, expected) => {
    // A name of its own: a dropped model may still be found until it is collected.
    const base = tableOf(name)
    const next = change(base)
    const keep = await load(base)
    const { result, texts } = await counted(() => load(next))
    expect(texts).toEqual(expected)
    await expectFresh(result, next)
    // The vectors of the live model stay as they were.
    await expectFresh(keep, base)
  })

  it('takes rows from the closest live table, not only from the newest', async () => {
    const one = tableOf('one')
    const keep = [await load(one), await load(tableOf('two')), await load(tableOf('three'))]
    const { texts } = await counted(() => load(one.with(3, added('one changed'))))
    expect(texts).toEqual(['one changed'])
    expect(keep).toHaveLength(3)
  })

  it.each([1000, 10_000])('still shares rotated rows when every 10th row is replaced (%i rows)', async (count) => {
    const base = tableOf(`periodic-${count}`, count)
    const keep = await load(base)
    const half = count >> 1
    const rotated = [...base.slice(half), ...base.slice(0, half)]
    const edited = rotated.map((row, index) =>
      index % 10 === 0 ? { id: row.id, text: `periodic-${count}-new-${index}` } : { id: row.id, text: row.text },
    )
    const { result, texts } = await counted(() => load(edited))
    // 90% of rows come from `base`; only the 10% replaced rows are encoded.
    expect(texts).toHaveLength(count / 10)
    const expected = edited.filter((_, index) => index % 10 === 0).map((row) => row.text)
    expect(texts).toEqual(expected)
    await expectFresh(result, edited)
    await expectFresh(keep, base)
  })

  it('deduplicates repeated texts within a cold table and encodes each unique text once', async () => {
    const table: TableRow[] = Array.from({ length: 200 }, (_, index) => ({
      id: `dedup-${index}`,
      text: `cold dedup entry ${index % 20}`,
    }))
    const { result, texts } = await counted(() => load(table))
    expect(texts).toHaveLength(20)
    await expectFresh(result, table)
  })

  it('counts a table loaded again as the newest, so later tables do not push it out of reach', async () => {
    const table = tableOf('kept')
    const models = [await load(table)]
    for (let k = 0; k < 63; k++) models.push(await load(tableOf(`other ${k}`)))
    models.push(await load(table), await load(tableOf('one more')))
    const { result, texts } = await counted(() => load(table))
    expect(texts).toEqual([])
    await expectFresh(result, table)
    expect(models).toHaveLength(66)
  })

  it('does not search a large live table by text for a few missing rows', async () => {
    const large = tableOf('large', 100)
    const few = large.slice(0, 20).toReversed()
    const keep = await load(large)
    const { result, texts } = await counted(() => load(few))
    expect(texts).toEqual(few.map((row) => row.text))
    await expectFresh(result, few)
    await expectFresh(keep, large)
  })

  it('encodes a table too small to pay for comparing the weights', async () => {
    const rows = Math.ceil(plan(retrieveModel).size / 1000)
    const smallest = tableOf('smallest', rows)
    const keep = [await load(smallest), await load(smallest.slice(1))]
    expect((await counted(() => load(smallest))).texts).toEqual([])
    const { result, texts } = await counted(() => load(smallest.slice(1)))
    expect(texts).toHaveLength(rows - 1)
    await expectFresh(result, smallest.slice(1))
    expect(keep).toHaveLength(2)
  })

  it('shares rows between loads that start together', async () => {
    const table = tableOf('together')
    const { result, texts } = await counted(() => Promise.all(Array.from({ length: 5 }, () => load(table))))
    expect(texts).toHaveLength(table.length)
    for (const model of result) await expectFresh(model, table)
  })

  it('keeps long, empty, Unicode and lone surrogate texts apart', async () => {
    const long = 'long '.repeat(200)
    const special = ['', ' ', '  ', long, `${long}x`, 'é', 'e\u0301', '\ud800 x', '\udc00 x', '__proto__', '東京 😀']
    const table = special.map((text, index) => ({ id: `s${index}`, text }))
    const keep = await load(table)
    const shuffled = [...table.toReversed(), added('\ud801 x')]
    const { result, texts } = await counted(() => load(shuffled))
    expect(texts).toEqual(['\ud801 x'])
    await expectFresh(result, shuffled)
    await expectFresh(keep, table)
  })

  it('reads the caller table once, so a later change to it reaches no model', async () => {
    const table = tableOf('mutated').map((row) => ({ ...row }))
    const before = structuredClone(table)
    const first = await load(table)
    table[0]!.text = 'changed in place'
    table.reverse()
    const { result, texts } = await counted(() => load(table))
    expect(texts).toEqual(['changed in place'])
    await expectFresh(result, table)
    await expectFresh(first, before)
  })

  it('goes on when the model it took rows from is destroyed', async () => {
    const table = tableOf('destroyed')
    const first = await load(table)
    const second = await load(table)
    await first.destroy()
    expect((await first.run('x'))[0]?.code).toBe('RUN_MODEL_DESTROYED')
    const { result, texts } = await counted(() => load(table))
    expect(texts).toEqual([])
    await expectFresh(second, table)
    await expectFresh(result, table)
  })

  it('reports a bad table with the same error while a good one is live, and encodes nothing', async () => {
    const table = tableOf('errors')
    const keep = await load(table)
    const { result, texts } = await counted(() => load([...table, { id: 'id-3', text: 'x' }, { id: '', text: 'y' }]))
    expect(texts).toEqual([])
    const [error] = await result.run('x')
    expect(error?.code).toBe('RUN_TABLE_MISSING')
    expect(error?.message).toContain('table[40] repeats the id of an earlier row')
    expect((await (await load([])).run('x'))[0]?.code).toBe('RUN_TABLE_MISSING')
    await expectFresh(keep, table)
  })
})

describe('loads that overlap', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('encodes a table once for loads that start before or during its encode', async () => {
    yieldOften()
    const table = tableOf('overlap', 400)
    const changed = table.with(200, added('overlap changed'))
    const { result, texts } = await counted(async () => {
      const early = [load(table), load(table), load(changed)]
      await reach(50, 400)
      return Promise.all([...early, load(table)])
    })
    expect(texts).toEqual([...table.map((row) => row.text), 'overlap changed'])
    for (const [index, model] of result.entries()) await expectFresh(model, index === 2 ? changed : table)
  })

  it('does not hold up a load that can take no rows from the running encode', async () => {
    yieldOften()
    const large = tableOf('running', 2000)
    // The first rows of the running table: too few to be worth finishing it.
    const small = large.slice(0, 40)
    const other = seededWeights(retrieveModel, 6)
    let done = false
    const { result, texts } = await counted(async () => {
      const running = load(large).finally(() => {
        done = true
      })
      const beside = await Promise.all([load(small), load(large.slice(0, 40), other.bytes)])
      expect(done).toBe(false)
      return [await running, ...beside] as const
    })
    expect(texts).toHaveLength(2080)
    await expectFresh(result[0], large)
    await expectFresh(result[1], small)
    await expectFresh(result[2], large.slice(0, 40), other.weights)
  })

  it('finishes the encode of a load abandoned before it joins, and encodes no row twice', async () => {
    yieldOften()
    const messages = losableMessages()
    const table = tableOf('abandoned', 400)
    messages.lose(1)
    const settled = vi.fn()
    const { result, texts } = await counted(() => {
      void load(table).finally(settled)
      return load(table)
    })
    expect(messages.lost()).toBe(1)
    expect(settled).not.toHaveBeenCalled()
    expect(texts).toEqual(table.map((row) => row.text))
    await expectFresh(result, table)
  })

  it.each([1, 2, 3])('goes on when %i of 4 loads are abandoned in the middle of the encode', async (count) => {
    yieldOften()
    const messages = losableMessages()
    const table = tableOf(`abandoned ${count}`, 400)
    const loaded: Model[] = []
    const { texts } = await counted(async () => {
      for (let k = 0; k < 4; k++) void load(table).then((model) => loaded.push(model))
      await reach(50, 400)
      messages.lose(count)
      while (loaded.length < 4 - count) await new Promise((resolve) => setImmediate(resolve))
    })
    await new Promise((resolve) => setImmediate(resolve))
    expect(messages.lost()).toBe(count)
    expect(loaded).toHaveLength(4 - count)
    expect(texts).toEqual(table.map((row) => row.text))
    for (const model of loaded) await expectFresh(model, table)
  })

  it('does not hold an encode that every load abandoned', async () => {
    yieldOften()
    const messages = losableMessages()
    const table = tableOf('let go of', 400)
    messages.lose(1)
    const refs = [abandon(table)]
    expect(messages.lost()).toBe(1)
    await collectGarbage()
    expect(alive(refs)).toBe(0)
    const { result, texts } = await counted(() => load(table))
    expect(texts).toHaveLength(400)
    await expectFresh(result, table)
  })

  it('runs one slice between two tasks, however many loads share the encode', async () => {
    yieldOften()
    const table = tableOf('one slice', 400)
    let last = 0
    let most = 0
    const { result } = await counted(async () => {
      let loading = true
      const turn = () => {
        most = Math.max(most, featurized.length - last)
        last = featurized.length
        if (loading) setImmediate(turn)
      }
      const loads = Promise.all(Array.from({ length: 5 }, () => load(table)))
      turn()
      const models = await loads
      loading = false
      return models
    })
    // A slice is the rows of one stretch of 256 UTF-16 units: 14 to 17 of these.
    expect(most).toBeLessThan(2 * 17)
    for (const model of result) await expectFresh(model, table)
  })

  it('encodes the rows itself when the load it joined fails', async () => {
    yieldOften()
    const table = tableOf('failed', 200)
    failing.text = table[150]!.text
    const { result, texts } = await counted(() => Promise.all([load(table), load(table), load(table)]))
    expect((await result[0].run('x'))[0]?.message).toContain('no memory')
    expect(texts).toHaveLength(151 + 200)
    await expectFresh(result[1], table)
    await expectFresh(result[2], table)
  })

  it('yields while it encodes missing rows, and keeps taken rows whose model is destroyed and dropped', async () => {
    yieldOften()
    const base = tableOf('source', 300)
    const next = [...base, ...tableOf('missing', 300).map(({ id, text }) => ({ id: `new-${id}`, text }))]
    let source: Model | undefined = await load(base)
    const { result, texts } = await counted(async () => {
      const loading = load(next)
      await reach(20, 300)
      await source?.destroy()
      source = undefined
      await collectGarbage()
      expect(featurized.length).toBeLessThan(300)
      return loading
    })
    expect(texts).toEqual(next.slice(300).map((row) => row.text))
    await expectFresh(result, next)
  })
})

describe('models that share no rows', () => {
  it('encodes every row for other weights of the same definition, down to one bit', async () => {
    const table = tableOf('weights')
    const keep = await load(table)
    const other = seededWeights(retrieveModel, 5)
    const { result, texts } = await counted(() => load(table, other.bytes))
    expect(texts).toHaveLength(table.length)
    await expectFresh(result, table, other.weights)
    await expectFresh(keep, table)

    const modelPlan = plan(retrieveModel)
    const zero = file.weights.slice()
    zero[zero.length - 1] = 0
    const negativeZero = zero.slice()
    negativeZero[zero.length - 1] = -0
    const rows = tableOf('zero')
    const first = await shareTable(modelPlan, zero, checkTable(rows))
    expect((await counted(() => shareTable(modelPlan, negativeZero, checkTable(rows)))).texts).toHaveLength(rows.length)
    expect((await counted(() => shareTable(modelPlan, zero.slice(), checkTable(rows)))).texts).toEqual([])
    expect(first.rows.weights).toBe(zero)
  })

  it('compares the definition itself when two definitions have one hash', async () => {
    const rows = tableOf('hash')
    const modelPlan = plan(retrieveModel)
    const shorter = plan({ ...retrieveModel, input: { ...retrieveModel.input, max: 2 } })
    const first = await shareTable(modelPlan, file.weights, checkTable(rows))
    const { result, texts } = await counted(() =>
      shareTable({ ...shorter, hash: modelPlan.hash }, file.weights, checkTable(rows)),
    )
    expect(texts).toHaveLength(rows.length)
    expect(result.table.vectors).toEqual(encodeTable(shorter, file.weights, rows).vectors)
    expect(first.table.vectors).not.toEqual(result.table.vectors)
  })
})

describe('shareTable', () => {
  it('copies vectors bit by bit, also when they are not finite', async () => {
    const modelPlan = plan(retrieveModel)
    const weights = file.weights.slice()
    // The last weights are the biases of the head's linear step.
    weights[weights.length - 1] = Number.NaN
    weights[weights.length - 2] = Number.POSITIVE_INFINITY
    const rows = tableOf('non-finite')
    const first = await shareTable(modelPlan, weights, checkTable(rows))
    const next = [added('added'), ...rows]
    const second = await shareTable(modelPlan, weights.slice(), checkTable(next))
    expect(first.table.vectors.some((value) => Number.isNaN(value))).toBe(true)
    expect(bits(second.table.vectors)).toEqual(bits(encodeTable(modelPlan, weights, next).vectors))
    expect(second.table.vectors).not.toBe(first.table.vectors)
  })

  it('reuses an older exact match when a newer table ties on sampled rows', async () => {
    const modelPlan = plan(retrieveModel)
    const rows = tableOf('sample tie', 64)
    const older = await shareTable(modelPlan, file.weights, checkTable(rows))
    // The first sample is row 0 and the second is at least row 4.
    const edited = rows.with(1, added('unsampled change'))
    const newer = await shareTable(modelPlan, file.weights, checkTable(edited))
    const { result, texts } = await counted(() => shareTable(modelPlan, file.weights, checkTable(rows)))
    expect(texts).toEqual([])
    expect(result.table.vectors).not.toBe(newer.table.vectors)
    expect(result.table.vectors).toBe(older.table.vectors)
  })

  it('gives equal texts one vectors, texts and weights array', async () => {
    const modelPlan = plan(retrieveModel)
    const rows = tableOf('one array')
    const first = await shareTable(modelPlan, file.weights, checkTable(rows))
    const second = await shareTable(modelPlan, file.weights.slice(), checkTable(rows))
    expect(second.rows).toBe(first.rows)
    expect(second.table.vectors).toBe(first.table.vectors)
    expect(second.table.ids).not.toBe(first.table.ids)
  })

  it('keeps nothing of dropped models alive, and forgets them at the next load', async () => {
    const refs: WeakRef<object>[] = []
    for (let k = 0; k < 20; k++) refs.push(...(await loadAndDrop(tableOf(`dropped ${k}`))))
    await collectGarbage()
    expect(alive(refs)).toBe(0)
    const keep = await load(tableOf('kept'))
    const deref = vi.spyOn(WeakRef.prototype, 'deref')
    try {
      await load(tableOf('after'))
      // One look to remove dead references and one to compare, for each table still referenced: far below 2 * 20.
      expect(deref.mock.calls.length).toBeLessThanOrEqual(8)
    } finally {
      deref.mockRestore()
    }
    expect(keep.inspect().head).toBe('retrieve')
  })

  it('lets go of the texts at destroy() while the app still holds the model', async () => {
    const table = tableOf('let go')
    const model = await load(table)
    const refs = [new WeakRef((await shareTable(plan(retrieveModel), file.weights.slice(), checkTable(table))).rows)]
    await collectGarbage()
    expect(alive(refs)).toBe(1)
    await model.destroy()
    await collectGarbage()
    expect(alive(refs)).toBe(0)
    expect(model.inspect().head).toBe('retrieve')
  })
})
