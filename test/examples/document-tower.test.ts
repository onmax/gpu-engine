import { describe, expect, it } from 'vite-plus/test'
import definition from '../../examples/document-search/document-search.model.ts'
import { createIndex } from '../../examples/document-search/search.ts'
import { batchOf, batchLoss, fitTower } from '../../examples/document-search/tower.ts'
import { plan } from '../../src/kit/plan.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { initWeights, prepareExamples, prepareTable } from '../../src/train/trainer.ts'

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
