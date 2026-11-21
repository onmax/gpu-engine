// Scores the model, the baselines and the oracle on named sets (SPEC.md section 6, Scores). Owner: H3.
// The model runs the one forward pass (src/kit/forward.ts, the CPU runtime's code) on the weights it is given; callers
// pass quantized weights, so no float score is ever reported.

import { headForwardOps } from '../heads/index.ts'
import { featurize } from '../kit/featurize.ts'
import { forward } from '../kit/forward.ts'
import { kindOf, plan as planOf } from '../kit/plan.ts'
import type { EvalDefinition, Example, Head, HeadOutput, ModelInput, ModelPlan, Project, ScoreTable } from '../types.ts'

/** The eval definition as the harness calls it: inputs are whatever the data rows hold. */
type Evaluation = EvalDefinition<unknown, ModelInput>

/** One example scored by every method, with the values the model and the reference decoded to. */
export interface ExampleScore {
  readonly model: number
  readonly baselines: Readonly<Record<string, number>>
  readonly oracle: number
  readonly predicted: unknown
  readonly reference: unknown
}

/**
 * A user's baselines and decode are typed for their own input, and the harness hands them each data row's input as
 * the row holds it: text, or `{ text, flags }` for a model with flag rows.
 */
function takesRowInputs(evaluation: EvalDefinition): evaluation is Evaluation {
  return typeof evaluation.metric === 'function'
}

function evaluationOf(project: Pick<Project, 'evaluation'>): Evaluation {
  const { evaluation } = project
  if (!takesRowInputs(evaluation)) throw new TypeError('the eval definition has no metric function')
  return evaluation
}

function decodeHead(head: Head, logits: Float32Array, count: number): HeadOutput<Head> {
  switch (head.kind) {
    case 'tag':
      return headForwardOps.tag.decode(head, logits, count)
    case 'pooled':
      return headForwardOps.pooled.decode(head, logits, count)
    case 'retrieve':
      return headForwardOps.retrieve.decode(head, logits, count)
    default:
      throw new Error(`no decode for head kind '${kindOf(head)}'`)
  }
}

/** The raw head output for one input. */
export function headOutput(modelPlan: ModelPlan, weights: Float32Array, input: ModelInput): HeadOutput<Head> {
  const rows = featurize(modelPlan.definition.input, input)
  const logits = forward(modelPlan, weights, rows.rows, rows.count)
  return decodeHead(modelPlan.definition.head, logits, rows.count)
}

function checked(value: unknown, method: string, set: string, index: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  // Only the place is named, never the example.
  throw new TypeError(`metric returned ${String(value)} for ${method} on ${set} row ${index + 1}, expected a number`)
}

interface Scorer {
  readonly evaluation: Evaluation
  readonly decode: (raw: unknown, input: ModelInput) => unknown
}

function scorer(project: Pick<Project, 'evaluation'>): Scorer {
  const evaluation = evaluationOf(project)
  const { decode } = evaluation
  return { evaluation, decode: decode === undefined ? (raw) => raw : decode }
}

function reference({ decode }: Scorer, example: Example): unknown {
  return example.expect === undefined ? decode(example.gold, example.input) : example.expect
}

/** Every method's score on every example of one set, in order. */
export function scoreExamples(
  project: Pick<Project, 'evaluation'>,
  modelPlan: ModelPlan,
  weights: Float32Array,
  set: string,
  examples: readonly Example[],
): ExampleScore[] {
  const context = scorer(project)
  const { metric, baselines } = context.evaluation
  return examples.map((example, index) => {
    const expected = reference(context, example)
    const predicted = context.decode(headOutput(modelPlan, weights, example.input), example.input)
    const byBaseline: Record<string, number> = {}
    for (const [name, baseline] of Object.entries(baselines)) {
      byBaseline[name] = checked(metric(baseline(example.input), expected), name, set, index)
    }
    const oracle = checked(metric(context.decode(example.gold, example.input), expected), 'oracle', set, index)
    const model = checked(metric(predicted, expected), 'model', set, index)
    return { model, baselines: byBaseline, oracle, predicted, reference: expected }
  })
}

function mean(values: readonly number[]): number {
  return values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length
}

/** The model's mean score per named set, without the baselines and the oracle. The trainer's dev scorer uses it. */
export function modelScores(
  project: Pick<Project, 'evaluation'>,
  modelPlan: ModelPlan,
  weights: Float32Array,
  sets: Readonly<Record<string, readonly Example[]>>,
): Record<string, number> {
  const context = scorer(project)
  const { metric } = context.evaluation
  const scores: Record<string, number> = {}
  for (const [set, examples] of Object.entries(sets)) {
    const each = examples.map((example, index) => {
      const predicted = context.decode(headOutput(modelPlan, weights, example.input), example.input)
      return checked(metric(predicted, reference(context, example)), 'model', set, index)
    })
    scores[set] = mean(each)
  }
  return scores
}

/** The mean of the model's scores over the sets: the dev score. */
export function meanScore(scores: Readonly<Record<string, number>>): number {
  return mean(Object.values(scores))
}

/** One table per split: the model, each baseline and the oracle per named set. Aggregates only. */
export function evaluate(
  project: Pick<Project, 'model' | 'evaluation'>,
  weights: Float32Array,
  sets: Readonly<Record<string, readonly Example[]>>,
): ScoreTable {
  const modelPlan = planOf(project.model)
  const table: Record<string, ScoreTable[string]> = {}
  for (const [set, examples] of Object.entries(sets)) {
    const scores = scoreExamples(project, modelPlan, weights, set, examples)
    const baselines: Record<string, number> = {}
    for (const name of Object.keys(project.evaluation.baselines)) {
      baselines[name] = mean(scores.map((score) => score.baselines[name] ?? 0))
    }
    table[set] = {
      examples: examples.length,
      model: mean(scores.map((score) => score.model)),
      baselines,
      oracle: mean(scores.map((score) => score.oracle)),
    }
  }
  return table
}
