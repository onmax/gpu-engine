import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import {
  createModelScorer,
  evaluate,
  meanScore,
  modelScores,
  scoreExamples,
  scoreSets,
} from '../../src/harness/evaluate.ts'
import { loadProject } from '../../src/harness/project.ts'
import { plan } from '../../src/kit/plan.ts'
import { initWeights } from '../../src/train/trainer.ts'
import { createRandom } from '../../src/kit/rng.ts'
import type { EvalDefinition, Example, Project, TableRow } from '../../src/types.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const retrieveFixture = join(import.meta.dirname, '../fixtures/project-retrieve')

/** Zero weights give equal logits, so the tag head decodes every token to its first label, `number`. */
async function zeroModel() {
  const project = await loadProject(fixture)
  const modelPlan = plan(project.model)
  return { project, modelPlan, weights: new Float32Array(modelPlan.size) }
}

const examples: Example[] = [
  { input: 'Ana has 3 cats', gold: ['name', 'other', 'number', 'other'] },
  { input: '7 8', gold: ['number', 'number'] },
]

describe('evaluate', () => {
  it('scores the model, every baseline and the oracle per named set, aggregates only', async () => {
    const { project, weights } = await zeroModel()
    const table = evaluate(project, weights, { main: examples, other: examples.slice(1) })
    expect(table).toEqual({
      main: { examples: 2, model: (1 / 4 + 1) / 2, baselines: { rules: 1 }, oracle: 1 },
      other: { examples: 1, model: 1, baselines: { rules: 1 }, oracle: 1 },
    })
  })

  it('keeps __proto__ as a set and baseline name in training and evaluation', async () => {
    const { project, modelPlan, weights } = await zeroModel()
    const evaluation = { ...project.evaluation, baselines: { ['__proto__']: () => ['number', 'number'] } }
    const custom = { ...project, evaluation }
    const sets = { ['__proto__']: examples.slice(1) }
    expect(modelScores(custom, modelPlan, weights, sets)).toEqual({ ['__proto__']: 1 })
    expect(evaluate(custom, weights, sets)).toEqual({
      ['__proto__']: { examples: 1, model: 1, baselines: { ['__proto__']: 1 }, oracle: 1 },
    })
  })

  it('compares against `expect` when a row has one, the oracle included', async () => {
    const { project, weights } = await zeroModel()
    const table = evaluate(project, weights, { main: [{ input: '7', gold: ['number'], expect: ['other'] }] })
    expect(table.main).toEqual({ examples: 1, model: 0, baselines: { rules: 0 }, oracle: 0 })
  })

  it('runs `decode` on the head output and on the gold', async () => {
    const { project, weights } = await zeroModel()
    const evaluation: EvalDefinition = {
      ...project.evaluation,
      decode: (raw) => (Array.isArray(raw) ? raw.filter((tag) => tag === 'number').length : -1),
      metric: (pred, gold) => (pred === gold ? 1 : 0),
      baselines: { two: () => 2, words: (input) => (typeof input === 'string' ? input.split(' ').length : -1) },
    }
    const custom: Project = { ...project, evaluation }
    const [first, second] = scoreExamples(custom, plan(custom.model), weights, 'main', examples)
    expect(first).toEqual({ model: 0, baselines: { two: 0, words: 0 }, oracle: 1, predicted: 4, reference: 1 })
    expect(second).toEqual({ model: 1, baselines: { two: 1, words: 1 }, oracle: 1, predicted: 2, reference: 2 })
  })

  it('hands decode and the baselines the text of a { text } row when the model has no flag rows', async () => {
    const { project, weights } = await zeroModel()
    const seen: unknown[] = []
    const evaluation: EvalDefinition = {
      ...project.evaluation,
      decode: (_raw, input) => {
        seen.push(input)
        return 0
      },
      metric: () => 1,
      baselines: {
        text: (input) => {
          seen.push(input)
          return 0
        },
      },
    }
    scoreExamples({ ...project, evaluation }, plan(project.model), weights, 'main', [
      { input: { text: '7 8' }, gold: ['number', 'number'] },
    ])
    expect(seen.length).toBeGreaterThan(0)
    for (const input of seen) expect(input).toBe('7 8')
  })

  it('gives the trainer the same model scores as the table, and the dev score is their mean', async () => {
    const { project, modelPlan, weights } = await zeroModel()
    const sets = { main: examples, other: examples.slice(1) }
    const scores = modelScores(project, modelPlan, weights, sets)
    const table = evaluate(project, weights, sets)
    expect(scores).toEqual({ main: table.main?.model, other: table.other?.model })
    expect(meanScore(scores)).toBe((5 / 8 + 1) / 2)
    const reusable = createModelScorer(project, modelPlan, sets)
    expect(reusable(weights)).toEqual(scores)
    expect(reusable(weights)).toEqual(scores)
  })

  it('names the place, never the example, when the metric returns no number', async () => {
    const { project, weights } = await zeroModel()
    const evaluation = { ...project.evaluation, metric: () => Number.NaN }
    const run = () => evaluate({ ...project, evaluation }, weights, { main: examples })
    expect(run).toThrow('metric returned NaN for rules on main row 1, expected a number')
    expect(run).not.toThrow(/Ana/u)
  })
})

/** A synthetic two-row table that counts how often scoring reads a row's text. */
function countedTable(): { table: TableRow[]; reads: () => number } {
  let reads = 0
  const row = (id: string, text: string): TableRow => ({
    id,
    get text() {
      reads++
      return text
    },
  })
  return { table: [row('open', 'open file'), row('save', 'save file')], reads: () => reads }
}

async function retrieveModel() {
  const loaded = await loadProject(retrieveFixture)
  const modelPlan = plan(loaded.model)
  const evaluation: EvalDefinition = {
    ...loaded.evaluation,
    decode: (raw) => {
      const top: unknown = Array.isArray(raw) ? raw[0] : undefined
      return typeof top === 'object' && top !== null && 'id' in top ? top.id : undefined
    },
    metric: (pred, gold) => (pred === gold ? 1 : 0),
    baselines: { open: () => 'open' },
  }
  const weights = (seed: number) => initWeights(modelPlan, createRandom(seed))
  return { project: { ...loaded, evaluation }, modelPlan, weights }
}

const queries: Readonly<Record<string, readonly Example[]>> = {
  first: [{ input: 'open file', gold: ['open'] }],
  second: [
    { input: 'save file', gold: ['save'] },
    { input: 'open', gold: ['open'] },
  ],
  third: [{ input: 'file save', gold: ['save'] }],
}

describe('scoring a retrieve head on several sets', () => {
  it('encodes the table once per scoring call, not once per set', async () => {
    const { project, modelPlan, weights } = await retrieveModel()
    const { table, reads } = countedTable()
    const scored = evaluate({ ...project, table }, weights(1), queries)
    expect(reads()).toBe(table.length)
    expect(Object.keys(scored)).toEqual(['first', 'second', 'third'])
    expect(Object.values(scored).map((set) => set.examples)).toEqual([1, 2, 1])
    for (const set of Object.values(scored)) expect(set.oracle).toBe(1)

    const before = reads()
    const each = Object.fromEntries(scoreSets({ ...project, table }, modelPlan, weights(1), queries))
    expect(reads() - before).toBe(table.length)
    expect(Object.keys(each)).toEqual(['first', 'second', 'third'])
    expect(Object.values(each).map((scores) => scores.length)).toEqual([1, 2, 1])
  })

  it('scores each set when it is consumed', async () => {
    const { project, modelPlan, weights } = await retrieveModel()
    const { table, reads } = countedTable()
    const sets = {
      first: [{ input: 'open file', gold: ['open'] }],
      second: [
        {
          get input(): string {
            throw new Error('second input read')
          },
          gold: ['save'],
        },
      ],
    }
    const scores = scoreSets({ ...project, table }, modelPlan, weights(1), sets)
    expect(reads()).toBe(0)
    expect(scores.next().value?.[0]).toBe('first')
    expect(reads()).toBe(table.length)
    expect(() => scores.next()).toThrow('second input read')
    expect(reads()).toBe(table.length)
  })

  it('scores each set as a call of its own would, and encodes again for other weights', async () => {
    const { project, modelPlan, weights } = await retrieveModel()
    const { table, reads } = countedTable()
    const scored = { ...project, table }
    const reusable = createModelScorer(scored, modelPlan, queries)
    for (const seed of [1, 2]) {
      const w = weights(seed)
      const together = Object.fromEntries(scoreSets(scored, modelPlan, w, queries))
      const apart = Object.fromEntries(
        Object.entries(queries).map(([set, rows]) => [set, scoreExamples(scored, modelPlan, w, set, rows)]),
      )
      expect(together).toEqual(apart)
      expect(reusable(w)).toEqual(modelScores(scored, modelPlan, w, queries))
    }
    // Per seed: one encode for the sets together, one per set apart, one for modelScores; reusable reads the table once.
    expect(reads()).toBe((2 * (1 + 3 + 1) + 1) * table.length)
  })

  it('reads no table and needs none when there are no sets', async () => {
    const { project, modelPlan, weights } = await retrieveModel()
    const { table, reads } = countedTable()
    expect(evaluate({ ...project, table }, weights(1), {})).toEqual({})
    expect([...scoreSets({ ...project, table: undefined }, modelPlan, weights(1), {})]).toEqual([])
    expect(reads()).toBe(0)
    expect(() => evaluate({ ...project, table: undefined }, weights(1), { first: [] })).toThrow('RUN_TABLE_MISSING')
  })
})
