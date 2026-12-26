import { describe, expect, it } from 'vite-plus/test'
import definition from '../../examples/document-search/document-search.model.ts'
import { createIndex } from '../../examples/document-search/search.ts'
import { batchOf, batchLoss, fitTower } from '../../examples/document-search/tower.ts'
import { scoreRows } from '../../src/heads/retrieve.ts'
import { retrieveTrain, scoreBackward } from '../../src/heads/retrieve.train.ts'
import { forward } from '../../src/kit/forward.ts'
import type { OpCache } from '../../src/kit/ops.ts'
import { plan } from '../../src/kit/plan.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { backwardWalk, initWeights, prepareExamples, prepareTable } from '../../src/train/trainer.ts'

const tiny = {
  ...definition,
  input: { ...definition.input, rows: [{ kind: 'hash', buckets: 64, k: 2 }] },
  net: [
    { kind: 'embed', size: 4 },
    { kind: 'dense', size: 4, activation: 'tanh' },
  ],
  head: { kind: 'retrieve', size: 4 },
} as const
const table = ['reset a password', 'export a file', 'recover an account', 'print a page'].map((text, i) => ({
  id: String(i),
  text,
}))
const rows = [
  { input: 'lost login', gold: ['0', '2'] },
  { input: 'save to disk', gold: ['1'] },
  { input: 'paper copy', gold: ['3'] },
]

describe('document search tower', () => {
  it('fits the weight budget', () => {
    const model = plan(definition)
    expect(encode(toWeightsFile(model, new Float32Array(model.size))).byteLength).toBeLessThan(500_000)
    expect(model.outWidth).toBe(64)
  })

  it('counts every answer in a batch as right and no candidate twice', () => {
    const model = plan(tiny)
    const prepared = prepareExamples(model, [rows[0]!, { input: 'forgot it', gold: ['2'] }], prepareTable(model, table))
    const batch = batchOf(prepared, [0, 1], createRandom(1))
    expect(new Set(batch.candidates).size).toBe(batch.candidates.length)
    for (const [i, example] of prepared.entries()) {
      const expected = batch.candidates.flatMap((id, j) => (example.gold.includes(id) ? [j] : []))
      expect(Array.from(batch.gold[i]!)).toEqual(expected)
    }
  })

  it.each([false, true])('matches finite differences, with a teacher: %s', (distilled) => {
    const model = plan(tiny)
    const prepared = prepareTable(model, table)
    const examples = prepareExamples(model, rows, prepared)
    const weights = initWeights(model, createRandom(3)).map((value, i) => value + Math.sin(i * i) / 2)
    const gold = examples.map((example) => example.gold)
    const shares = [0.1, 0.2, 0.3, 0.4]
    const targets = distilled
      ? rows.map((_, i) => Float32Array.from(shares, (_share, j) => shares[(i + j) % 4]!))
      : undefined
    const loss = (at: Float32Array, grads = new Float32Array(model.size)) =>
      batchLoss({ plan: model, weights: at, queries: examples, passages: prepared.rows, gold, targets, grads })
    const grads = new Float32Array(model.size)
    loss(weights, grads)
    for (let i = 0; i < model.size; i++) {
      const up = weights.slice()
      const down = weights.slice()
      up[i]! += 1e-2
      down[i]! -= 1e-2
      expect(grads[i]).toBeCloseTo((loss(up) - loss(down)) / (up[i]! - down[i]!), 4)
    }
  })

  it.each([false, true])('matches reference scoreBackward loss and gradients, with a teacher: %s', (distilled) => {
    const model = plan(tiny)
    const prepared = prepareTable(model, table)
    const examples = prepareExamples(model, rows, prepared)
    const weights = initWeights(model, createRandom(9)).map((value, i) => value + Math.cos(i) / 3)
    const gold = examples.map((example) => example.gold)
    const shares = [0.1, 0.2, 0.3, 0.4]
    const targets = distilled
      ? rows.map((_, i) => Float32Array.from(shares, (_share, j) => shares[(i + j) % 4]!))
      : undefined

    const actualGrads = new Float32Array(model.size)
    const actualLoss = batchLoss({
      plan: model,
      weights,
      queries: examples,
      passages: prepared.rows,
      gold,
      targets,
      grads: actualGrads,
    })

    // Reference implementation using scoreBackward directly.
    const size = model.outWidth
    const queries = examples.map(({ rows: tokenRows, n }) => {
      const caches: OpCache[] = []
      return { n, caches, vector: forward(model, weights, tokenRows, n, caches) }
    })
    const passages = prepared.rows.map(({ rows: tokenRows, n }) => {
      const caches: OpCache[] = []
      return { n, caches, vector: forward(model, weights, tokenRows, n, caches) }
    })
    const count = passages.length
    const vectors = new Float32Array(count * size)
    for (const [j, { vector }] of passages.entries()) vectors.set(vector, j * size)
    const dVectors = new Float32Array(count * size)
    const refGrads = new Float32Array(model.size)
    let total = 0
    for (const [i, { n, caches, vector }] of queries.entries()) {
      const scores = scoreRows(vector, vectors, count, size)
      let { loss, dLogits } = retrieveTrain.loss({ kind: 'retrieve', size }, scores, gold[i]!, n)
      const target = targets?.[i]
      if (target) {
        const max = scores.reduce((a, b) => Math.max(a, b))
        const expScores = scores.map((score) => Math.exp(score - max))
        const sum = expScores.reduce((a, b) => a + b)
        const student = expScores.map((value) => value / sum)
        loss = (loss - target.reduce((acc, value, j) => acc + value * Math.log(student[j]!), 0)) / 2
        dLogits = dLogits.map((value, j) => (value + student[j]! - target[j]!) / 2)
      }
      total += loss
      const dScores = dLogits.map((value) => value / queries.length)
      const { dQuery, dTable } = scoreBackward(vector, vectors, count, size, dScores)
      for (let k = 0; k < dTable.length; k++) dVectors[k]! += dTable[k]!
      backwardWalk(model, weights, caches, dQuery, n, refGrads)
    }
    for (const [j, { n, caches }] of passages.entries()) {
      backwardWalk(model, weights, caches, dVectors.slice(j * size, (j + 1) * size), n, refGrads)
    }
    const refLoss = total / queries.length

    expect(actualLoss).toBeCloseTo(refLoss, 6)
    for (let i = 0; i < model.size; i++) {
      expect(actualGrads[i]).toBeCloseTo(refGrads[i]!, 5)
    }
  })

  it('learns paraphrases that share no word with their passage, and repeats exactly', () => {
    const options = { seed: 1, epochs: 200, batch: 3, learningRate: 0.05, wordDropout: 0.1 }
    const run = fitTower(tiny, { table, rows }, { table, rows }, options)
    const index = createIndex(
      table.map((row) => row.text),
      run.bytes,
    )
    for (const row of rows) expect(row.gold).toContain(String(index.neural(row.input)[0]))
    expect(fitTower(tiny, { table, rows }, { table, rows }, options).bytes).toEqual(run.bytes)
  })
})
