import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import { evaluate, meanScore, modelScores, scoreExamples } from '../../src/harness/evaluate.ts'
import { loadProject } from '../../src/harness/project.ts'
import { plan } from '../../src/kit/plan.ts'
import type { EvalDefinition, Example, Project } from '../../src/types.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')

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
  })

  it('names the place, never the example, when the metric returns no number', async () => {
    const { project, weights } = await zeroModel()
    const evaluation = { ...project.evaluation, metric: () => Number.NaN }
    const run = () => evaluate({ ...project, evaluation }, weights, { main: examples })
    expect(run).toThrow('metric returned NaN for rules on main row 1, expected a number')
    expect(run).not.toThrow(/Ana/u)
  })
})
