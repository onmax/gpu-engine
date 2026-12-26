// Scores the model, the baselines and the oracle on named sets (SPEC.md section 6, Scores). Owner: H3.
// The model runs the one forward pass (src/kit/forward.ts, the CPU runtime's code) on the weights it is given; callers
// pass quantized weights, so no float score is ever reported. A retrieve head scores against `project.table`, encoded
// once per scoring call with the weights being scored, and its gold ids become the ranking a perfect model gives.

import { engineError } from '../errors.ts'
import { headForwardOps } from '../heads/index.ts'
import { goldRanking } from '../heads/retrieve.gold.ts'
import { scoreRows } from '../heads/retrieve.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, forward } from '../kit/forward.ts'
import { kindOf, plan as planOf } from '../kit/plan.ts'
import { encodeTable } from '../runtime/encode-table.ts'
import { type EncodedTable } from '../runtime/table.ts'
import type {
  EvalDefinition,
  Example,
  Gold,
  Head,
  HeadOutput,
  ModelDefinition,
  ModelInput,
  ModelPlan,
  Project,
  ScoreTable,
} from '../types.ts'

/** What scoring reads from the package: the eval definition and, for a retrieve head, the table rows. */
type Scored = Pick<Project, 'evaluation'> & Partial<Pick<Project, 'table'>>

/** The eval definition as the harness calls it. */
type Evaluation = EvalDefinition

/** One example scored by every method, with the values the model and the reference decoded to. */
export interface ExampleScore {
  readonly model: number
  readonly baselines: Readonly<Record<string, number>>
  readonly oracle: number
  readonly predicted: unknown
  readonly reference: unknown
}

/**
 * The input `decode` and the baselines receive for a data row's input (SPEC.md section 11): the text for a model
 * without flag rows, so a `{ text }` row reaches them as a string, else the input as the row holds it.
 */
export function evalInput(definition: Pick<ModelDefinition, 'input'>): (input: ModelInput) => ModelInput {
  const flags = definition.input.rows.some((row) => row.kind === 'flag')
  return flags ? (input) => input : (input) => (typeof input === 'string' ? input : input.text)
}

function evaluationOf(project: Scored): Evaluation {
  const { evaluation } = project
  if (typeof evaluation.metric !== 'function') throw new TypeError('the eval definition has no metric function')
  return evaluation
}

export function decodeHead(head: Head, logits: Float32Array, count: number, table?: EncodedTable): HeadOutput<Head> {
  switch (head.kind) {
    case 'tag':
      return headForwardOps.tag.decode(head, logits, count)
    case 'pooled':
      return headForwardOps.pooled.decode(head, logits, count)
    case 'retrieve':
      return headForwardOps.retrieve.decode(head, logits, count, table?.ids)
    default:
      throw new Error(`no decode for head kind '${kindOf(head)}'`)
  }
}

/** A retrieve head's table encoded with `weights`, `undefined` for other heads. `RUN_TABLE_MISSING` without rows. */
export function scoringTable(project: Scored, modelPlan: ModelPlan, weights: Float32Array): EncodedTable | undefined {
  if (modelPlan.definition.head.kind !== 'retrieve') return undefined
  const { table } = project
  if (table === undefined || table.length === 0) {
    throw engineError('RUN_TABLE_MISSING', `a retrieve head is scored against eval.table, and it has no rows`)
  }
  const encoded = encodeTable(modelPlan, weights, table)
  Object.freeze(encoded.ids)
  return encoded
}

/** The raw head output for one input. A retrieve head needs `table`, from `scoringTable`, and ranks its rows. */
export function headOutput(
  modelPlan: ModelPlan,
  weights: Float32Array,
  input: ModelInput,
  table?: EncodedTable,
): HeadOutput<Head> {
  const rows = featurize(modelPlan.definition.input, input)
  let logits = forward(modelPlan, weights, rows.rows, rows.count)
  if (modelPlan.definition.head.kind === 'retrieve') {
    if (table === undefined) throw engineError('RUN_TABLE_MISSING', 'a retrieve head needs the encoded table')
    logits = scoreRows(logits, table.vectors, table.rows, table.size)
  }
  return decodeHead(modelPlan.definition.head, logits, rows.count, table)
}

function checked(value: unknown, method: string, set: string, index: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  // Only the place is named, never the example.
  throw new TypeError(`metric returned ${String(value)} for ${method} on ${set} row ${index + 1}, expected a number`)
}

interface Scorer {
  readonly evaluation: Evaluation
  readonly decode: (raw: unknown, input: ModelInput) => unknown
  /** The input the baselines and `decode` receive for a row's input. */
  readonly input: (input: ModelInput) => ModelInput
  readonly table: EncodedTable | undefined
  /** Gold in the shape of the head's output: a retrieve head's ids as a ranking, any other gold as it is. */
  readonly gold: (gold: Gold) => unknown
  /** The decoded model output for one input. */
  readonly predict: (input: ModelInput) => unknown
}

function scorer(project: Scored, modelPlan: ModelPlan, weights: Float32Array): Scorer {
  const evaluation = evaluationOf(project)
  const { decode: userDecode } = evaluation
  const toEvalInput = evalInput(modelPlan.definition)
  const decode =
    userDecode === undefined
      ? (raw: unknown) => raw
      : (raw: unknown, row: ModelInput) => userDecode(raw, toEvalInput(row))
  const table = scoringTable(project, modelPlan, weights)
  const { input: inputSpec, head } = modelPlan.definition
  const rowsBuf = new Int32Array(modelPlan.maxTokens * modelPlan.slots)
  const scratch = createForwardScratch(modelPlan)
  const scoreBuf = table === undefined ? undefined : new Float32Array(table.rows)
  const isRetrieve = head.kind === 'retrieve'
  return {
    evaluation,
    decode,
    input: toEvalInput,
    table,
    gold: (gold) => (table === undefined ? gold : goldRanking(gold, table.ids)),
    predict: (input) => {
      const rows = featurize(inputSpec, input, rowsBuf)
      let logits = forward(modelPlan, weights, rows.rows, rows.count, undefined, undefined, scratch)
      if (isRetrieve) {
        if (table === undefined) throw engineError('RUN_TABLE_MISSING', 'a retrieve head needs the encoded table')
        logits = scoreRows(logits, table.vectors, table.rows, table.size, scoreBuf)
      }
      return decode(decodeHead(head, logits, rows.count, table), input)
    },
  }
}

function reference(context: Scorer, example: Example): unknown {
  return example.expect === undefined ? context.decode(context.gold(example.gold), example.input) : example.expect
}

function scoreWith(context: Scorer, set: string, examples: readonly Example[]): ExampleScore[] {
  const { metric, baselines } = context.evaluation
  return examples.map((example, index) => {
    const goldDecoded =
      example.expect === undefined ? context.decode(context.gold(example.gold), example.input) : undefined
    const expected = example.expect === undefined ? goldDecoded : example.expect
    const predicted = context.predict(example.input)
    const byBaseline: Record<string, number> = Object.create(null)
    for (const [name, baseline] of Object.entries(baselines)) {
      byBaseline[name] = checked(metric(baseline(context.input(example.input)), expected), name, set, index)
    }
    const oracleValue =
      example.expect === undefined ? goldDecoded : context.decode(context.gold(example.gold), example.input)
    const oracle = checked(metric(oracleValue, expected), 'oracle', set, index)
    const model = checked(metric(predicted, expected), 'model', set, index)
    return { model, baselines: byBaseline, oracle, predicted, reference: expected }
  })
}

/** Every method's score on every example of one set, in order. */
export function scoreExamples(
  project: Scored,
  modelPlan: ModelPlan,
  weights: Float32Array,
  set: string,
  examples: readonly Example[],
): ExampleScore[] {
  return scoreWith(scorer(project, modelPlan, weights), set, examples)
}

/**
 * @yields Every method's score on every example of each set, in set order, from one scorer.
 */
export function* scoreSets(
  project: Scored,
  modelPlan: ModelPlan,
  weights: Float32Array,
  sets: Readonly<Record<string, readonly Example[]>>,
): Generator<readonly [string, ExampleScore[]], void> {
  let context: Scorer | undefined
  for (const [set, examples] of Object.entries(sets)) {
    context ??= scorer(project, modelPlan, weights)
    yield [set, scoreWith(context, set, examples)]
  }
}

function mean(values: readonly number[]): number {
  return values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length
}

/** The model's mean score per named set, without the baselines and the oracle. The trainer's dev scorer uses it. */
export function modelScores(
  project: Scored,
  modelPlan: ModelPlan,
  weights: Float32Array,
  sets: Readonly<Record<string, readonly Example[]>>,
): Record<string, number> {
  const context = scorer(project, modelPlan, weights)
  const { metric } = context.evaluation
  const scores: Record<string, number> = Object.create(null)
  for (const [set, examples] of Object.entries(sets)) {
    const each = examples.map((example, index) => {
      const predicted = context.predict(example.input)
      return checked(metric(predicted, reference(context, example)), 'model', set, index)
    })
    scores[set] = mean(each)
  }
  return scores
}

interface PreparedEvalRow {
  readonly rows: Int32Array
  readonly count: number
}

interface PreparedEvalExample extends PreparedEvalRow {
  readonly input: ModelInput
  readonly expected: unknown
}

/**
 * A reusable dev scorer for multi-epoch training (`loop`): lazily featurizes table rows and dev examples once,
 * caches decoded references, and reuses scratch and score buffers across every epoch and seed.
 */
export function createModelScorer(
  project: Scored,
  modelPlan: ModelPlan,
  sets: Readonly<Record<string, readonly Example[]>>,
): (weights: Float32Array) => Record<string, number> {
  let prepared:
    | {
        readonly evaluation: Evaluation
        readonly decode: (raw: unknown, input: ModelInput) => unknown
        readonly head: Head
        readonly scratch: ReturnType<typeof createForwardScratch>
        readonly tableRows?: readonly PreparedEvalRow[]
        readonly encodedTable?: EncodedTable
        readonly scoreBuf?: Float32Array
        readonly sets: readonly (readonly [string, readonly PreparedEvalExample[]])[]
      }
    | undefined

  const init = () => {
    const evaluation = evaluationOf(project)
    const { decode: userDecode } = evaluation
    const toEvalInput = evalInput(modelPlan.definition)
    const decode =
      userDecode === undefined
        ? (raw: unknown) => raw
        : (raw: unknown, row: ModelInput) => userDecode(raw, toEvalInput(row))
    const { input: inputSpec, head } = modelPlan.definition
    const scratch = createForwardScratch(modelPlan)
    let tableRows: PreparedEvalRow[] | undefined
    let encodedTable: EncodedTable | undefined
    let scoreBuf: Float32Array | undefined
    if (head.kind === 'retrieve') {
      const { table } = project
      if (table === undefined || table.length === 0) {
        throw engineError('RUN_TABLE_MISSING', `a retrieve head is scored against eval.table, and it has no rows`)
      }
      const ids = Object.freeze(table.map((row) => row.id))
      tableRows = table.map((row) => {
        const featured = featurize(inputSpec, row.text)
        return { rows: featured.rows, count: featured.count }
      })
      const size = modelPlan.outWidth
      encodedTable = { ids, rows: table.length, size, vectors: new Float32Array(table.length * size) }
      scoreBuf = new Float32Array(table.length)
    }
    const preparedSets = Object.entries(sets).map(([set, examples]): readonly [string, PreparedEvalExample[]] => [
      set,
      examples.map((example) => {
        const featured = featurize(inputSpec, example.input)
        const expected =
          example.expect === undefined
            ? decode(
                encodedTable === undefined ? example.gold : goldRanking(example.gold, encodedTable.ids),
                example.input,
              )
            : example.expect
        return { rows: featured.rows, count: featured.count, input: example.input, expected }
      }),
    ])
    return {
      evaluation,
      decode,
      head,
      scratch,
      ...(tableRows === undefined ? {} : { tableRows }),
      ...(encodedTable === undefined ? {} : { encodedTable }),
      ...(scoreBuf === undefined ? {} : { scoreBuf }),
      sets: preparedSets,
    }
  }

  return (weights: Float32Array): Record<string, number> => {
    prepared ??= init()
    const { evaluation, decode, head, scratch, tableRows, encodedTable, scoreBuf, sets: preparedSets } = prepared
    if (tableRows !== undefined && encodedTable !== undefined) {
      const { size, vectors } = encodedTable
      for (let r = 0; r < tableRows.length; r++) {
        const row = tableRows[r]!
        const out = forward(modelPlan, weights, row.rows, row.count, undefined, undefined, scratch)
        vectors.set(out.subarray(0, size), r * size)
      }
    }
    const { metric } = evaluation
    const scores: Record<string, number> = Object.create(null)
    for (let s = 0; s < preparedSets.length; s++) {
      const [set, examples] = preparedSets[s]!
      let sum = 0
      for (let index = 0; index < examples.length; index++) {
        const example = examples[index]!
        let logits = forward(modelPlan, weights, example.rows, example.count, undefined, undefined, scratch)
        if (encodedTable !== undefined) {
          logits = scoreRows(logits, encodedTable.vectors, encodedTable.rows, encodedTable.size, scoreBuf)
        }
        const predicted = decode(decodeHead(head, logits, example.count, encodedTable), example.input)
        sum += checked(metric(predicted, example.expected), 'model', set, index)
      }
      scores[set] = examples.length === 0 ? 0 : sum / examples.length
    }
    return scores
  }
}

/** The mean of the model's scores over the sets: the dev score. */
export function meanScore(scores: Readonly<Record<string, number>>): number {
  return mean(Object.values(scores))
}

/** One table per split: the model, each baseline and the oracle per named set. Aggregates only. */
export function evaluate(
  project: Pick<Project, 'model' | 'evaluation'> & Partial<Pick<Project, 'table'>>,
  weights: Float32Array,
  sets: Readonly<Record<string, readonly Example[]>>,
): ScoreTable {
  const modelPlan = planOf(project.model)
  const table: Record<string, ScoreTable[string]> = Object.create(null)
  for (const [set, scores] of scoreSets(project, modelPlan, weights, sets)) {
    const baselines: Record<string, number> = Object.create(null)
    for (const name of Object.keys(project.evaluation.baselines)) {
      baselines[name] = mean(scores.map((score) => score.baselines[name] ?? 0))
    }
    table[set] = {
      examples: scores.length,
      model: mean(scores.map((score) => score.model)),
      baselines,
      oracle: mean(scores.map((score) => score.oracle)),
    }
  }
  return table
}
