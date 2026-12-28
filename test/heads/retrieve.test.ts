import { describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { goldRanking, goldRows } from '../../src/heads/retrieve.gold.ts'
import { rankRows, retrieve, retrieveDecode, topRows } from '../../src/heads/retrieve.ts'
import { retrieveLossOnly, retrieveTrain, sampleCandidates } from '../../src/heads/retrieve.train.ts'
import { loadModel } from '../../src/index.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { adamStep, createAdam, scheduledRate } from '../../src/train/adam.ts'
import { initWeights, lossAndGradients, prepareExamples, prepareTable, train } from '../../src/train/trainer.ts'
import { createRandom } from '../../src/kit/rng.ts'
import type { Example, RetrieveHead, TableRow, TrainOptions } from '../../src/types.ts'
import { retrieveModel, retrieveTask } from '../helpers/retrieve-task.ts'

const head: RetrieveHead = { kind: 'retrieve', size: 4 }
const ids = ['open', 'save', 'quit']

function assertTopRowsBitExact(
  many: readonly string[],
  scores: Float32Array,
  limits: readonly number[],
  label: string,
): void {
  const full = retrieveDecode(head, scores, many.length, many)
  for (const limit of new Set(limits)) {
    if (limit < 1) continue
    const top = topRows(many, scores, limit)
    const expected = full.slice(0, limit)
    const at = `${label}, n=${many.length}, limit=${limit}`
    expect(top.length, at).toBe(expected.length)
    const same = top.every(
      (match, k) => Object.is(match.id, expected[k]?.id) && Object.is(match.score, expected[k]?.score),
    )
    expect(same, at).toBe(true)
  }
}

function codeOf(run: () => unknown): string | undefined {
  try {
    run()
  } catch (error) {
    return error instanceof GpuEngineError ? error.diagnostic.code : 'not a GpuEngineError'
  }
  return undefined
}

async function codeOfAsync(run: () => Promise<unknown>): Promise<string | undefined> {
  try {
    await run()
  } catch (error) {
    return error instanceof GpuEngineError ? error.diagnostic.code : `not a GpuEngineError: ${String(error)}`
  }
  return undefined
}

describe('retrieve decode', () => {
  it('ranks every row by score, highest first, table order on a tie', () => {
    expect(retrieve.decode(head, Float32Array.of(0.5, 2, 0.5), 3, ids)).toEqual([
      { id: 'save', score: 2 },
      { id: 'open', score: 0.5 },
      { id: 'quit', score: 0.5 },
    ])
    expect(rankRows(ids, [1, 1, 1]).map((match) => match.id)).toEqual(ids)
  })

  it('keeps table order among tied rows of a large table', () => {
    const many = Array.from({ length: 200 }, (_, row) => `row-${row}`)
    const scores = Float32Array.from(many, (_, row) => (row * 7) % 3)
    const expected = [2, 1, 0].flatMap((score) => many.filter((_, row) => (row * 7) % 3 === score))
    expect(rankRows(many, scores).map((match) => match.id)).toEqual(expected)
  })

  it('gives the first rows of the full ranking at any limit, table size and score order', () => {
    const random = createRandom(9)
    const orders: Readonly<Record<string, (row: number, rows: number) => number>> = {
      random: () => random() * 20 - 10,
      rising: (row) => row / 7,
      falling: (row) => -row / 7,
      tied: () => 1.5,
      'few values': () => Math.floor(random() * 5) - 2,
      'zeros of both signs': (row) => (row % 3 === 0 ? -0 : 0),
      'rising, then tied': (row, rows) => Math.min(row, rows >> 1),
      extremes: () => (random() < 0.5 ? -1 : 1) * (random() < 0.5 ? 3.4028234663852886e38 : 1e-45),
    }
    for (const rows of [1, 2, 3, 20, 63, 64, 65, 127, 128, 200, 256, 257, 1024, 1025, 5000]) {
      const many = Array.from({ length: rows }, (_, row) => `row-${row}`)
      for (const [name, score] of Object.entries(orders)) {
        const scores = Float32Array.from({ length: rows }, (_, row) => score(row, rows))
        const full = rankRows(many, scores)
        const limits = [
          1,
          2,
          3,
          10,
          31,
          32,
          64,
          65,
          rows >> 6,
          (rows >> 6) + 1,
          rows >> 1,
          (rows >> 1) + 1,
          rows - 1,
          rows,
        ]
        for (const limit of new Set([...limits, rows + 1, Number.MAX_SAFE_INTEGER])) {
          if (limit < 1) continue
          const top = topRows(many, scores, limit)
          const at = `${rows} rows, ${name}, limit ${limit}`
          expect(top.length, at).toBe(Math.min(limit, rows))
          // `Object.is` tells -0 from 0: a kept row reports its own score.
          const same = top.every((match, k) => match.id === full[k]?.id && Object.is(match.score, full[k]?.score))
          expect(same, at).toBe(true)
        }
      }
    }
  })

  it('matches retrieveDecode bit-exactly across large tables, sampled selection, ties, extremes and fallbacks', () => {
    const random = createRandom(17)
    const sampleLimits = [1, 10, 32, 100, 500, 2000, 5000]
    const makeDistributions = (n: number): Readonly<Record<string, Float32Array>> => {
      const fill = (fn: (row: number) => number) => Float32Array.from({ length: n }, (_, row) => fn(row))
      const tailCount = Math.min(n, Math.max(1, Math.min(200, n >> 4)))
      const subnormals = [
        -Number.POSITIVE_INFINITY,
        -1e-40,
        -1.401298464324817e-45,
        -0,
        0,
        1.401298464324817e-45,
        1e-40,
        Number.POSITIVE_INFINITY,
      ]
      return {
        random: fill(() => random() * 20 - 10),
        rising: fill((row) => row * 0.01),
        falling: fill((row) => -row * 0.01),
        'all-equal': new Float32Array(n).fill(1.5),
        'heavy ties at threshold': fill((row) => {
          if (row % 250 === 0) return 5
          if (row % 10 === 0) return 1
          return -1
        }),
        'tail spikes': fill((row) => (row >= n - tailCount ? 100 + (row - (n - tailCount)) : random())),
        'negative and positive zero ties': fill((row) => {
          if (row % 100 === 0) return 1
          if (row % 3 === 0) return -0
          if (row % 3 === 1) return 0
          return -1
        }),
        'subnormals and infinities': fill((row) => subnormals[row % subnormals.length]!),
      }
    }

    for (const n of [1, 10, 64, 1000, 20_000, 100_000]) {
      const many = Array.from({ length: n }, (_, row) => `row-${row}`)
      const limits = [...sampleLimits.filter((l) => l < n), n]
      for (const [name, scores] of Object.entries(makeDistributions(n))) {
        assertTopRowsBitExact(many, scores, limits, name)
      }
    }

    // Explicit adversarial fallback tests at n = 20_000:
    // 1. Sample underflow: put high scores specifically at sampled positions, fewer than limit, so tau is too high.
    const nAdv = 20_000
    const advIds = Array.from({ length: nAdv }, (_, row) => `row-${row}`)
    const sampleSize = Math.min(2048, Math.max(128, nAdv >> 7))
    const step = nAdv / sampleSize
    const sampledIndices = Array.from({ length: sampleSize }, (_, j) =>
      Math.floor((j + ((j * 2654435761) >>> 0) / 4294967296) * step),
    )

    const underflowScores = new Float32Array(nAdv)
    for (let k = 0; k < 40; k++) underflowScores[sampledIndices[k]!] = 100
    assertTopRowsBitExact(advIds, underflowScores, [1, 10, 32, 100, 500], 'sample underflow fallback')

    // 2. Sample overflow: put low score 0 at every sampled position and high scores > 0 everywhere else.
    const overflowScores = Float32Array.from({ length: nAdv }, (_, row) => 1 + (row % 97) * 0.01)
    for (const idx of sampledIndices) overflowScores[idx] = 0
    assertTopRowsBitExact(advIds, overflowScores, [1, 10, 32, 100, 500], 'sample overflow fallback')

    // 3. Subarray with non-zero byteOffset into a larger buffer.
    const backing = new Float32Array(nAdv + 13)
    for (let i = 0; i < backing.length; i++) backing[i] = random() * 20 - 10
    const sliced = backing.subarray(7, 7 + nAdv)
    assertTopRowsBitExact(advIds, sliced, [1, 10, 32, 100, 500, 2000], 'non-zero byteOffset subarray')
  })

  it('puts the gold rows first in gold order, then the rest in table order', () => {
    const many = Array.from({ length: 50 }, (_, row) => `row-${row}`)
    const ranking = goldRanking(['row-40', 'row-3', 'row-17'], many)
    expect(ranking.slice(0, 3)).toEqual([
      { id: 'row-40', score: 1 },
      { id: 'row-3', score: 1 },
      { id: 'row-17', score: 1 },
    ])
    expect(ranking.slice(3)).toEqual(
      many.filter((id) => !['row-40', 'row-3', 'row-17'].includes(id)).map((id) => ({ id, score: 0 })),
    )
  })

  it('reports RUN_TABLE_MISSING without ids', () => {
    expect(codeOf(() => retrieve.decode(head, Float32Array.of(1), 1))).toBe('RUN_TABLE_MISSING')
    expect(codeOf(() => retrieve.decode(head, new Float32Array(0), 1, []))).toBe('RUN_TABLE_MISSING')
  })

  it('turns gold ids into the ranking a perfect model gives', () => {
    expect(goldRanking(['quit', 'open'], ids)).toEqual([
      { id: 'quit', score: 1 },
      { id: 'open', score: 1 },
      { id: 'save', score: 0 },
    ])
  })
})

describe('retrieve gold encoding', () => {
  it('maps ids to row indices in gold order', () => {
    expect([...retrieveTrain.encodeGold(head, ['quit', 'open'], { count: 2, tokens: 2 }, ids)]).toEqual([2, 0])
  })

  it('reports the first bad id after a long list in gold order', () => {
    const table = Object.freeze(Array.from({ length: 512 }, (_, i) => String(i)))
    const gold = table.toReversed()
    expect(goldRows(gold, table)).toEqual(gold.map(Number))
    expect(() => goldRows([...gold, '123', 'missing'], table)).toThrow(/gold\[512\] repeats/)
    expect(() => goldRows([...gold, 'missing', '123'], table)).toThrow(/gold\[512\] names none/)
  })

  it('caches frozen id arrays without serving stale results for mutated unfrozen arrays', () => {
    const frozen = Object.freeze(['a', 'b', 'c', 'b'])
    expect(goldRows(['c', 'b'], frozen)).toEqual([2, 1])
    expect(goldRows(['a', 'b'], frozen)).toEqual([0, 1])

    const mutable = ['a', 'b', 'c']
    expect(goldRows(['b'], mutable)).toEqual([1])
    mutable[1] = 'x'
    mutable[2] = 'b'
    expect(goldRows(['b'], mutable)).toEqual([2])
  })

  it('retrieveLossOnly matches retrieveTrain.loss bitwise across gold counts and edge values', () => {
    const cases: { scores: Float32Array; gold: Int32Array }[] = [
      { scores: Float32Array.of(1.5, -0.25, 3.0, 0.0, -2.5), gold: Int32Array.of(2) },
      { scores: Float32Array.of(1.5, -0.25, 3.0, 0.0, -2.5), gold: Int32Array.of(4, 1) },
      { scores: Float32Array.of(1.5, -0.25, 3.0, 0.0, -2.5), gold: Int32Array.of(3, 0, 2) },
      { scores: Float32Array.of(1.5, -0.25, 3.0, 0.0, -2.5), gold: Int32Array.of(2, 2, 0) },
      { scores: Float32Array.of(80, 81, 79, 82), gold: Int32Array.of(1, 3, 0) },
      { scores: Float32Array.of(1, Number.NaN, 2), gold: Int32Array.of(0) },
      { scores: Float32Array.of(Number.POSITIVE_INFINITY, 1, 2), gold: Int32Array.of(0) },
    ]
    for (const { scores, gold } of cases) {
      const expected = retrieveTrain.loss(head, scores, gold, 1).loss
      const actual = retrieveLossOnly(scores, scores.length, gold)
      expect(Object.is(actual, expected)).toBe(true)
    }
  })

  it('reports DATA_LABEL_UNKNOWN for an id that names no row, without the id', () => {
    expect(codeOf(() => retrieveTrain.encodeGold(head, ['close'], { count: 1, tokens: 1 }, ids))).toBe(
      'DATA_LABEL_UNKNOWN',
    )
    try {
      retrieveTrain.encodeGold(head, ['close'], { count: 1, tokens: 1 }, ids)
    } catch (error) {
      expect(String(error)).not.toContain('close')
    }
  })

  it('reports DATA_ROW_INVALID for gold that is not a non-empty array of distinct ids', () => {
    expect(codeOf(() => retrieveTrain.encodeGold(head, 'open', { count: 1, tokens: 1 }, ids))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => retrieveTrain.encodeGold(head, [], { count: 1, tokens: 1 }, ids))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => retrieveTrain.encodeGold(head, [1, 2], { count: 1, tokens: 1 }, ids))).toBe('DATA_ROW_INVALID')
    expect(codeOf(() => retrieveTrain.encodeGold(head, ['open', 'open'], { count: 1, tokens: 1 }, ids))).toBe(
      'DATA_ROW_INVALID',
    )
  })

  it('reports RUN_TABLE_MISSING without a table', () => {
    expect(codeOf(() => retrieveTrain.encodeGold(head, ['open'], { count: 1, tokens: 1 }))).toBe('RUN_TABLE_MISSING')
  })
})

/** The definition of the draw: the first places of a Fisher-Yates shuffle over every row that is not gold. */
const listed = (gold: readonly number[], rows: number, negatives: number, random: () => number): number[] => {
  const others = Array.from({ length: rows }, (_, row) => row).filter((row) => !gold.includes(row))
  const take = Math.min(negatives, others.length)
  for (let j = 0; j < take; j++) {
    const k = j + Math.floor(random() * (others.length - j))
    ;[others[j], others[k]] = [others[k] ?? 0, others[j] ?? 0]
  }
  return [...gold, ...others.slice(0, take)]
}

describe('retrieve negatives', () => {
  it('puts the gold rows first, then distinct other rows, the same for the same seed', () => {
    const a = sampleCandidates(Int32Array.of(4, 1), 10, 5, createRandom(3))
    expect(a.slice(0, 2)).toEqual([4, 1])
    expect(a).toHaveLength(7)
    expect(new Set(a).size).toBe(7)
    expect(sampleCandidates(Int32Array.of(4, 1), 10, 5, createRandom(3))).toEqual(a)
  })

  it('takes every other row when the table has no more', () => {
    expect(sampleCandidates(Int32Array.of(1), 3, 5, createRandom(1)).toSorted((a, b) => a - b)).toEqual([0, 1, 2])
  })

  it('gives the rows and the generator state of a shuffle over the listed other rows, for any table size', () => {
    const pick = createRandom(11)
    const upTo = (limit: number) => Math.floor(pick() * limit)
    for (let round = 0; round < 3000; round++) {
      // Small tables, tables near the size where the method changes, and large ones.
      const rows = 1 + upTo([8, 200, 2000][round % 3] ?? 8)
      const gold = [...new Set(Array.from({ length: 1 + upTo(5) }, () => upTo(rows)))]
      const negatives = 1 + upTo(12)
      const [a, b] = [createRandom(round), createRandom(round)]
      const label = `gold ${gold.join()} of ${rows}, ${negatives} negatives`
      expect(sampleCandidates(gold, rows, negatives, a), label).toEqual(listed(gold, rows, negatives, b))
      expect(a(), label).toBe(b())
    }
    // Gold at both ends and in one block, in a table of 100,000 rows.
    for (const gold of [[0], [99_999], [99_999, 0], [3, 2, 1, 0], [50_000, 50_001, 50_002]]) {
      const [a, b] = [createRandom(5), createRandom(5)]
      expect(sampleCandidates(gold, 100_000, 50, a)).toEqual(listed(gold, 100_000, 50, b))
      expect(a()).toBe(b())
    }
  })

  it('preserves the shuffle across large blocks of excluded rows and the sampling threshold', () => {
    const rows = 2048
    const all = Array.from({ length: rows }, (_, i) => i)
    for (const gold of [all, all.slice(0, 1500), all.slice(500), all.filter((i) => i % 2 === 0).toReversed()]) {
      for (const negatives of [127, 128, rows]) {
        const [a, b] = [createRandom(42), createRandom(42)]
        expect(sampleCandidates(gold, rows, negatives, a)).toEqual(listed(gold, rows, negatives, b))
        expect(a()).toBe(b())
      }
    }
  })

  it('draws every other row about equally often', () => {
    const random = createRandom(9)
    const counts = Array.from({ length: 6 }, () => 0)
    for (let k = 0; k < 6000; k++) {
      for (const row of sampleCandidates(Int32Array.of(0), 6, 2, random).slice(1)) counts[row] = (counts[row] ?? 0) + 1
    }
    expect(counts[0]).toBe(0)
    for (const count of counts.slice(1)) expect(Math.abs(count - 2400)).toBeLessThan(200)
  })
})

/** The share of queries whose first-ranked row is their gold row, through `loadModel` on the CPU. */
async function recallAt1(weights: Float32Array, table: readonly TableRow[], queries: readonly Example[]) {
  if (queries.length === 0) throw new Error('no queries')
  const modelPlan = plan(retrieveModel)
  const model = await loadModel(encode(toWeightsFile(modelPlan, weights)), {
    backend: 'cpu',
    definition: retrieveModel,
    table,
  })
  let hits = 0
  for (const query of queries) {
    const [error, ranking] = await model.run(query.input)
    if (error) throw new Error(`${error.code}: ${error.message}`)
    expect(ranking).toHaveLength(table.length)
    if (ranking[0]?.id === query.gold[0]) hits++
  }
  return hits / queries.length
}

describe('training a retrieve head', () => {
  const task = retrieveTask()
  const fillers = ['please', 'now', 'the', 'a', 'my', 'to']
  const options: TrainOptions = {
    seeds: [1],
    epochs: 30,
    batch: 16,
    learningRate: 0.02,
    warmup: 0.1,
    budgetSeconds: 60,
    negatives: 10,
  }
  const data = { train: task.queries(400, 1, fillers), dev: task.queries(100, 2, fillers), table: task.table }

  it('reaches recall at 1 of at least 0.9 on 200 held-out noisy copies of 20 rows, through train and loadModel', async () => {
    const heldOut = task.queries(200, 3, fillers)
    const known = new Set([...fillers, ...task.table.flatMap((row) => row.text.split(' '))])
    const clean = heldOut.filter(
      (query) => typeof query.input === 'string' && query.input.split(' ').every((word) => known.has(word)),
    )
    const result = await train(retrieveModel, data, options)
    expect(result.stoppedBy).toBe('epochs')
    expect(result.seconds).toBeLessThan(30)
    const untrained = await recallAt1(initWeights(result.plan, createRandom(1)), task.table, heldOut)
    const trained = await recallAt1(result.weights, task.table, heldOut)
    const withoutTypos = await recallAt1(result.weights, task.table, clean)
    // Measured: 0.925 trained against 0.04 for the same tower at its initial weights, and 1 on the 147 queries without
    // a misspelt word. Every miss has one: a word no training row holds reaches only the embed bias (docs/layers.md).
    expect(trained).toBeGreaterThanOrEqual(0.9)
    expect(untrained).toBeLessThan(0.2)
    expect(withoutTypos).toBe(1)
  }, 60_000)

  it('gives the same weights for the same seed', async () => {
    const short = { ...options, epochs: 2 }
    const a = await train(retrieveModel, data, short)
    const b = await train(retrieveModel, data, short)
    expect(a.weights).toEqual(b.weights)
  }, 30_000)

  it('draws the negatives of every step from the seed stream, after the initial weights', async () => {
    // Without quant, so every step runs on the float weights. With one train example the shuffle has nothing to swap
    // and draws nothing, so after the initial weights the stream feeds only the negatives. A warmup over all 3 steps
    // keeps every step's rate above 0, so every step's negatives reach the weights.
    const { quant: _, ...floatModel } = retrieveModel
    const modelPlan = plan(floatModel)
    const one = { ...data, train: data.train.slice(0, 1) }
    const short: TrainOptions = { ...options, seeds: [5], epochs: 3, batch: 1, warmup: 0.9, negatives: 3 }
    const result = await train(floatModel, one, short)

    const random = createRandom(5)
    const weights = initWeights(modelPlan, random)
    const adam = createAdam(modelPlan.size)
    const table = prepareTable(modelPlan, one.table)
    const [example] = prepareExamples(modelPlan, one.train, table)
    if (example === undefined) throw new Error('no train example')
    for (let step = 1; step <= 3; step++) {
      const candidates = sampleCandidates(example.gold, table.rows.length, 3, random)
      expect(candidates).toHaveLength(4)
      const grads = new Float32Array(modelPlan.size)
      lossAndGradients(modelPlan, weights, example, grads, 1, { table, candidates })
      adamStep(adam, weights, grads, step, scheduledRate(short.learningRate, short.warmup, step, 3))
    }
    expect(result.runs[0]?.last.weights).toEqual(weights)
  })

  it('reports RUN_TABLE_MISSING without a table and DEFINE_TRAIN_INVALID without negatives', async () => {
    expect(await codeOfAsync(() => train(retrieveModel, { train: data.train, dev: data.dev }, options))).toBe(
      'RUN_TABLE_MISSING',
    )
    const { negatives: _, ...without } = options
    await expect(train(retrieveModel, data, without)).rejects.toThrow(
      'DEFINE_TRAIN_INVALID: train.negatives is undefined, expected a positive integer (a retrieve head needs it)',
    )
    expect(await codeOfAsync(() => train(retrieveModel, data, { ...options, negatives: 0 }))).toBe(
      'DEFINE_TRAIN_INVALID',
    )
  })

  it('reports DATA_LABEL_UNKNOWN for a gold id outside the table', async () => {
    const bad = { ...data, train: [...data.train, { input: 'x', gold: ['row-99'] }] }
    expect(await codeOfAsync(() => train(retrieveModel, bad, options))).toBe('DATA_LABEL_UNKNOWN')
  })

  it('scores the dev set with the whole table when no scorer is given', async () => {
    const result = await train(retrieveModel, data, { ...options, epochs: 1, seeds: [2] })
    const devLoss = -(result.devBySeed['2'] ?? 0)
    // Twenty rows: a tower that ranks nothing scores about log(20) = 3.0; one epoch is already below it.
    expect(devLoss).toBeGreaterThan(0)
    expect(devLoss).toBeLessThan(Math.log(20))
  }, 30_000)

  it('ranks Float32Array scores via radix sort identically to stable comparator sort including ties, zeros, infinities, and NaN', () => {
    const count = 200
    const rowIds = Array.from({ length: count }, (_, i) => `row-${i}`)
    const scores = new Float32Array(count)
    for (let i = 0; i < count; i++) {
      scores[i] = Math.sin(i * 17.3) * 100
    }
    scores[3] = 0
    scores[7] = -0
    scores[11] = 0
    scores[19] = Number.POSITIVE_INFINITY
    scores[23] = Number.NEGATIVE_INFINITY
    scores[31] = 42.5
    scores[32] = 42.5
    scores[45] = -12.25
    scores[46] = -12.25
    const expected = rowIds.map((id, i) => ({ id, score: scores[i]! })).toSorted((a, b) => b.score - a.score)
    expect(rankRows(rowIds, scores)).toEqual(expected)

    const withNan = scores.slice()
    withNan[10] = Number.NaN
    const expectedNan = rowIds.map((id, i) => ({ id, score: withNan[i]! })).toSorted((a, b) => b.score - a.score)
    expect(rankRows(rowIds, withNan)).toEqual(expectedNan)
  })

  it('fills every entry of the ranking, on both sides of the radix sort threshold and when all rows tie', () => {
    for (const rows of [1, 63, 64, 65, 5000]) {
      const rowIds = Array.from({ length: rows }, (_, row) => `row-${row}`)
      for (const scores of [new Float32Array(rows).fill(2), Float32Array.from(rowIds, (_, row) => (row * 7) % 13)]) {
        const expected = rowIds
          .map((id, row) => ({ id, score: scores[row] ?? 0 }))
          .toSorted((a, b) => b.score - a.score)
        // Strict equality tells an entry that was never written from one that is there.
        expect(rankRows(rowIds, scores)).toStrictEqual(expected)
      }
    }
  })
})
