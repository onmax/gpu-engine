// Trains a retrieve tower with the other passages of a batch as candidates. The library trainer encodes sampled
// candidates again for every query, which is too slow for 50,000 pairs.
import { resolve } from 'node:path'
import { scoreRows } from '../../src/heads/retrieve.ts'
import { retrieveTrain } from '../../src/heads/retrieve.train.ts'
import { forward } from '../../src/kit/forward.ts'
import type { EncodedGold, OpCache } from '../../src/kit/ops.ts'
import { plan } from '../../src/kit/plan.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { encodeTable } from '../../src/runtime/encode-table.ts'
import { adamStep, createAdam, scheduledRate } from '../../src/train/adam.ts'
import {
  backwardWalk,
  initWeights,
  prepareExamples,
  prepareTable,
  shuffle,
  type PreparedExample,
} from '../../src/train/trainer.ts'
import type { Example, ModelDefinition, ModelPlan, Random, TableRow } from '../../src/types.ts'

/** Holds the public pairs and finished runs. Never committed. */
export const dataFolder = resolve(process.env['DOCUMENT_SEARCH_DATA'] ?? '.cache/experiment3')

export interface Split {
  readonly table: readonly TableRow[]
  readonly rows: readonly Example[]
}

/** Unit vectors from a larger model, one per training query and one per training passage. */
export interface Teacher {
  readonly size: number
  readonly queries: Float32Array
  readonly texts: Float32Array
}

export interface Batch {
  readonly rows: readonly number[]
  readonly candidates: readonly number[]
  /** For each row, the positions in `candidates` of every passage that answers it. */
  readonly gold: readonly EncodedGold[]
}

const TEACHER_TEMPERATURE = 0.05

/** One gold passage per query, drawn at random, pooled into distinct candidates. */
export function batchOf(examples: readonly PreparedExample[], rows: readonly number[], random: Random): Batch {
  const golds = rows.map((row) => examples[row]!.gold)
  const candidates = [...new Set(golds.map((gold) => gold[Math.floor(random() * gold.length)]!))]
  const positions = new Map(candidates.map((id, j) => [id, j]))
  return {
    rows,
    candidates,
    gold: golds.map((gold) => Int32Array.from(Array.from(gold).flatMap((id) => positions.get(id) ?? []))),
  }
}

function softmax(scores: Float32Array, scale = 1) {
  const max = scores.reduce((a, b) => Math.max(a, b))
  const weights = scores.map((score) => Math.exp((score - max) * scale))
  const sum = weights.reduce((a, b) => a + b)
  return weights.map((weight) => weight / sum)
}

type Tokens = Pick<PreparedExample, 'rows' | 'n'>

/** The teacher's softmax over the batch candidates, one per query. */
function teacherTargets(teacher: Teacher, { rows, candidates }: Batch) {
  const vector = (values: Float32Array, row: number) => values.subarray(row * teacher.size, (row + 1) * teacher.size)
  const texts = new Float32Array(candidates.length * teacher.size)
  for (const [j, id] of candidates.entries()) texts.set(vector(teacher.texts, id), j * teacher.size)
  return rows.map((row) =>
    softmax(scoreRows(vector(teacher.queries, row), texts, candidates.length, teacher.size), 1 / TEACHER_TEMPERATURE),
  )
}

interface BatchInput {
  readonly plan: ModelPlan
  readonly weights: Float32Array
  readonly queries: readonly Tokens[]
  readonly passages: readonly Tokens[]
  readonly gold: Batch['gold']
  readonly targets?: readonly Float32Array[] | undefined
  readonly grads: Float32Array
}

/** The mean loss of a batch, and its gradient added into `grads`. Each query and candidate is encoded once. */
export function batchLoss({ plan: model, weights, gold, targets, grads, ...batch }: BatchInput): number {
  const size = model.outWidth
  const encoded = (items: readonly Tokens[]) =>
    items.map(({ rows, n }) => {
      const caches: OpCache[] = []
      return { n, caches, vector: forward(model, weights, rows, n, caches) }
    })
  const queries = encoded(batch.queries)
  const passages = encoded(batch.passages)
  const count = passages.length
  const vectors = new Float32Array(count * size)
  for (const [j, { vector }] of passages.entries()) vectors.set(vector, j * size)
  const dVectors = new Float32Array(count * size)
  const scoresBuf = new Float32Array(count)
  const dQueryAcc = new Float64Array(size)
  const dQuery = new Float32Array(size)
  const scale = 1 / queries.length
  let total = 0
  for (const [i, { n, caches, vector }] of queries.entries()) {
    scoreRows(vector, vectors, count, size, scoresBuf)
    const { loss: baseLoss, dLogits } = retrieveTrain.loss({ kind: 'retrieve', size }, scoresBuf, gold[i]!, n)
    let loss = baseLoss
    const target = targets?.[i]
    if (target) {
      const student = softmax(scoresBuf)
      let ce = 0
      for (let j = 0; j < count; j++) ce += target[j]! * Math.log(student[j]!)
      loss = (loss - ce) / 2
      for (let j = 0; j < count; j++) dLogits[j] = (dLogits[j]! + student[j]! - target[j]!) / 2
    }
    total += loss
    dQueryAcc.fill(0)
    for (let r = 0; r < count; r++) {
      const d = dLogits[r]! * scale
      const base = r * size
      for (let k = 0; k < size; k++) {
        dQueryAcc[k] = dQueryAcc[k]! + d * vectors[base + k]!
        dVectors[base + k] = dVectors[base + k]! + d * vector[k]!
      }
    }
    for (let k = 0; k < size; k++) dQuery[k] = dQueryAcc[k]!
    backwardWalk(model, weights, caches, dQuery, n, grads)
  }
  for (const [j, { n, caches }] of passages.entries()) {
    backwardWalk(model, weights, caches, dVectors.subarray(j * size, (j + 1) * size), n, grads)
  }
  return total / queries.length
}

/** A copy without some of its words, and always with at least one. */
function dropWords({ rows, n }: Tokens, rate: number, random: Random): Tokens {
  const spared = Math.floor(random() * n)
  const slots = rows.length / n
  const kept: number[] = []
  for (let t = 0; t < n; t++)
    if (t === spared || random() >= rate) kept.push(...rows.subarray(t * slots, (t + 1) * slots))
  return { rows: Int32Array.from(kept), n: kept.length / slots }
}

/** Mean reciprocal rank of the first right passage among all dev passages. */
function reciprocalRank(
  model: ModelPlan,
  weights: Float32Array,
  rows: readonly PreparedExample[],
  table: Split['table'],
) {
  const { vectors } = encodeTable(model, weights, table)
  let total = 0
  for (const row of rows) {
    const scores = scoreRows(forward(model, weights, row.rows, row.n), vectors, table.length, model.outWidth)
    const right = Math.max(...Array.from(row.gold, (id) => scores[id]!))
    // An all-equal table must not score as a perfect one, so ties count against the model.
    total += 1 / scores.reduce((rank, score) => rank + Number(score >= right), 0)
  }
  return total / rows.length
}

export interface FitOptions {
  readonly seed: number
  readonly epochs: number
  readonly batch: number
  readonly learningRate: number
  /** The share of words left out of every training text, drawn again each time. */
  readonly wordDropout: number
  readonly teacher?: Teacher | undefined
  readonly onEpoch?: (epoch: { epoch: number; trainLoss: number; devRank: number; seconds: number }) => void
}

/** Trains one seed and returns the quantized checkpoint with the best dev rank. */
export function fitTower(definition: ModelDefinition, train: Split, dev: Split, options: FitOptions) {
  const started = performance.now()
  const model = plan(definition)
  const table = prepareTable(model, train.table)
  const examples = prepareExamples(model, train.rows, table)
  const devRows = prepareExamples(model, dev.rows, prepareTable(model, dev.table))
  const random = createRandom(options.seed)
  const master = initWeights(model, random)
  // With a zero table every text gets the same vector, and the gradients of a batch cancel. Rows no training word
  // reaches stay zero, so an unseen word still adds nothing.
  const embedding = model.ops[0]!
  for (const row of new Set([...table.rows, ...examples].flatMap(({ rows }) => Array.from(rows)))) {
    const at = embedding.tensors[0]!.offset + row * embedding.outWidth
    for (let k = at; k < at + embedding.outWidth; k++) master[k] = (random() * 2 - 1) * 0.1
  }
  const quantized = new Float32Array(model.size)
  const grads = new Float32Array(model.size)
  const adam = createAdam(model.size)
  const order = examples.map((_, i) => i)
  const total = options.epochs * Math.ceil(order.length / options.batch)
  const qatFrom = Math.round(model.definition.quant!.qatFrom * total)
  let best = { epoch: 0, devRank: 0, weights: quantized }
  let step = 0
  for (let epoch = 1; epoch <= options.epochs; epoch++) {
    shuffle(order, random)
    let trainLoss = 0
    for (let from = 0; from < order.length; from += options.batch) {
      const rows = order.slice(from, from + options.batch)
      const weights = step >= qatFrom ? quantized : master
      if (weights === quantized) quantizeInto(model, master, quantized)
      grads.fill(0)
      const batch = batchOf(examples, rows, random)
      const thin = (item: Tokens) => dropWords(item, options.wordDropout, random)
      const loss = batchLoss({
        plan: model,
        weights,
        queries: rows.map((row) => thin(examples[row]!)),
        passages: batch.candidates.map((id) => thin(table.rows[id]!)),
        gold: batch.gold,
        targets: options.teacher && teacherTargets(options.teacher, batch),
        grads,
      })
      trainLoss += (loss * rows.length) / order.length
      adamStep(adam, master, grads, ++step, scheduledRate(options.learningRate, 0.1, step, total))
    }
    const weights = new Float32Array(model.size)
    quantizeInto(model, master, weights)
    const devRank = reciprocalRank(model, weights, devRows, dev.table)
    if (devRank > best.devRank) best = { epoch, devRank, weights }
    options.onEpoch?.({ epoch, trainLoss, devRank, seconds: (performance.now() - started) / 1000 })
  }
  if (best.epoch === 0) throw new Error(`seed ${options.seed}: no checkpoint ranks a dev passage`)
  return {
    epoch: best.epoch,
    devRank: best.devRank,
    bytes: encode(toWeightsFile(model, best.weights)),
    seconds: (performance.now() - started) / 1000,
  }
}
