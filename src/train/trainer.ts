// The trainer: seeds, epochs, QAT, budget, best and last checkpoints (SPEC.md section 5, Trainer). Owner: T1.
//
// The forward pass is the one in src/kit/forward.ts, the same function the CPU runtime runs. The backward pass walks
// the same plan in reverse with the caches that forward filled, so it is generic over heads: a head only supplies
// `encodeGold` and `loss`. Nothing here touches the file system; checkpoints come back as weights.
// A retrieve head is the one exception: its loss compares the input with candidate table rows through the same tower,
// so a step runs the walk for the input and for each candidate, joined by the score step (`retrieveLoss`).

import { scoreRows } from '../heads/retrieve.ts'
import { retrieveLossOnly, sampleCandidates, scoreBackward } from '../heads/retrieve.train.ts'
import { headTrainOps } from '../heads/train.ts'
import { checkTrain } from '../define.ts'
import { engineError } from '../errors.ts'
import { featurize, tokenCount } from '../kit/featurize.ts'
import { forward } from '../kit/forward.ts'
import { createForwardScratch } from '../kit/forward.ts'
import type { EncodedGold, HeadTrainOp, OpCache, TrainOp } from '../kit/ops.ts'
import { kindOf, plan } from '../kit/plan.ts'
import { quantizeInto } from '../kit/quant.ts'
import { createRandom } from '../kit/rng.ts'
import { createTouchedRows, setTouchedRows } from '../layers/embed.train.ts'
import { trainOps } from '../layers/train.ts'
import type {
  DevScorer,
  Example,
  Head,
  ModelDefinition,
  ModelPlan,
  OpSpec,
  Random,
  SeedRun,
  TableRow,
  TrainCheckpoint,
  TrainOptions,
  TrainResult,
} from '../types.ts'
import { adamStepChecked, createAdam, scheduledRate } from './adam.ts'
import { checkSkipped, liveRanges } from './live.ts'

/** Examples per split for one training run, and the table a retrieve head scores against. */
export interface TrainData {
  readonly train: readonly Example[]
  readonly dev: readonly Example[]
  /** Required for a retrieve head (`RUN_TABLE_MISSING`), ignored by other heads. */
  readonly table?: readonly TableRow[]
}

/** An example as the trainer reads it: feature rows, token count and gold in the head's numeric form. */
export interface PreparedExample {
  readonly rows: Int32Array
  readonly n: number
  readonly gold: EncodedGold
}

function trainOpFor(spec: OpSpec): TrainOp {
  switch (spec.kind) {
    case 'embed':
      return trainOps.embed
    case 'conv':
      return trainOps.conv
    case 'biScan':
      return trainOps.biScan
    case 'dense':
      return trainOps.dense
    case 'tag':
      return headTrainOps.tag
    case 'pooled':
      return headTrainOps.pooled
    case 'retrieve':
      return headTrainOps.retrieve
    default:
      throw new Error(`no train op for kind '${kindOf(spec)}'`)
  }
}

function headTrainOpFor(head: Head): HeadTrainOp {
  switch (head.kind) {
    case 'tag':
      return headTrainOps.tag
    case 'pooled':
      return headTrainOps.pooled
    case 'retrieve':
      return headTrainOps.retrieve
    default:
      throw new Error(`no train op for head kind '${kindOf(head)}'`)
  }
}

/** A retrieve head's table: its ids and each row's text featurized once. Gold encodes as indices into `rows`. */
export interface PreparedTable {
  readonly ids: readonly string[]
  readonly rows: readonly Omit<PreparedExample, 'gold'>[]
}

/** For a retrieve head, the candidate rows of one example: its gold rows first, then sampled negatives. */
export interface Retrieval {
  readonly table: PreparedTable
  readonly candidates: readonly number[]
}

/** Featurizes every example once and encodes its gold for the head; a retrieve head's gold against `table`. */
export function prepareExamples(
  modelPlan: ModelPlan,
  examples: readonly Example[],
  table?: PreparedTable,
): PreparedExample[] {
  const { head: original, input } = modelPlan.definition
  // Share one immutable label order across this batch of examples.
  const head = original.kind === 'tag' ? { ...original, labels: Object.freeze([...original.labels]) } : original
  const headOp = headTrainOpFor(head)
  return examples.map((example) => {
    const { rows, count } = featurize(input, example.input)
    const tokens = { count, tokens: tokenCount(example.input) }
    return { rows, n: count, gold: headOp.encodeGold(head, example.gold, tokens, table?.ids) }
  })
}

/** Featurizes a retrieve head's table rows once. Throws `RUN_TABLE_MISSING` for an empty table. */
export function prepareTable(modelPlan: ModelPlan, table: readonly TableRow[] | undefined): PreparedTable {
  if (table === undefined || table.length === 0) {
    throw engineError('RUN_TABLE_MISSING', 'training a retrieve head needs `table`, its { id, text } rows')
  }
  const { input } = modelPlan.definition
  return {
    ids: Object.freeze(table.map((row) => row.id)),
    rows: table.map((row) => {
      const { rows, count } = featurize(input, row.text)
      return { rows, n: count }
    }),
  }
}

/** Fresh weights: every op's `init`, in plan order, from one seeded stream. */
export function initWeights(modelPlan: ModelPlan, random: Random): Float32Array {
  const weights = new Float32Array(modelPlan.size)
  for (const op of modelPlan.ops) trainOpFor(op.spec).init(op, weights, random)
  return weights
}

/**
 * The head's loss on one example, and its gradient times `scale` added into `grads`: the one forward pass with caches,
 * the head's `loss`, then every op's `backward` from the head to `embed`.
 */
export function lossAndGradients(
  modelPlan: ModelPlan,
  weights: Float32Array,
  example: PreparedExample,
  grads: Float32Array,
  scale = 1,
  retrieval?: Retrieval,
): number {
  if (retrieval !== undefined) return retrieveLoss(modelPlan, weights, example, retrieval, { grads, scale })
  const { head } = modelPlan.definition
  const caches: OpCache[] = []
  const logits = forward(modelPlan, weights, example.rows, example.n, caches)
  const { loss, dLogits } = headTrainOpFor(head).loss(head, logits, example.gold, example.n)
  backwardWalk(modelPlan, weights, caches, scaled(dLogits, scale), example.n, grads)
  return loss
}

function scaled(values: Float32Array, scale: number): Float32Array {
  if (scale !== 1) {
    for (let i = 0; i < values.length; i++) values[i] = values[i]! * scale
  }
  return values
}

/** Every op's `backward` from the head back to `embed`, over the caches one forward pass filled. */
export function backwardWalk(
  modelPlan: ModelPlan,
  weights: Float32Array,
  caches: readonly OpCache[],
  dLogits: Float32Array,
  n: number,
  grads: Float32Array,
): void {
  let dy: Float32Array | undefined = dLogits
  for (let index = modelPlan.ops.length - 1; index >= 0; index--) {
    const op = modelPlan.ops[index]
    const cache = caches[index]
    if (op === undefined || cache === undefined) throw new Error(`op ${index} has no forward cache`)
    if (dy === undefined) throw new Error(`op ${index + 1} returned no input gradient for op ${index}`)
    dy = trainOpFor(op.spec).backward(op, weights, grads, cache, dy, n)
  }
}

/** Cached forward output and op caches for one candidate table row within a single batch. */
interface CachedCandidate {
  readonly vector: Float32Array
  readonly cache: OpCache[]
}

let rightScratch = new Int32Array(0)

function rightPositions(count: number): Int32Array {
  if (rightScratch.length < count) {
    rightScratch = new Int32Array(count)
    for (let i = 0; i < count; i++) rightScratch[i] = i
  }
  return rightScratch.subarray(0, count)
}

/**
 * A retrieve head's loss on one example against its candidate rows: the tower on the input and on each candidate,
 * the score step, then the head's `loss` with the gold rows (the first candidates) as right. With `gradients`, the
 * score step's backward pass sends each side its gradient times `scale` and the walk runs once per tower pass.
 * When `candidateCache` is given (within one batch of fixed weights), reuse up to one query's worth of candidate
 * activations. Backward still walks every (example, candidate) pair in exact order.
 */
function retrieveLoss(
  modelPlan: ModelPlan,
  weights: Float32Array,
  example: PreparedExample,
  { table, candidates }: Retrieval,
  gradients?: { readonly grads: Float32Array; readonly scale: number },
  candidateCache?: Map<number, CachedCandidate>,
): number {
  const { head } = modelPlan.definition
  const size = modelPlan.outWidth
  const caches: OpCache[] | undefined = gradients === undefined ? undefined : []
  const query = forward(modelPlan, weights, example.rows, example.n, caches)
  const rowCaches: OpCache[][] = []
  const vectors = new Float32Array(candidates.length * size)
  for (let j = 0; j < candidates.length; j++) {
    const candidate = candidates[j]!
    const row = table.rows[candidate]
    if (row === undefined) throw new RangeError(`candidate ${candidate} is not a table row`)
    if (caches === undefined) {
      vectors.set(forward(modelPlan, weights, row.rows, row.n), j * size)
    } else if (candidateCache !== undefined) {
      let cached = candidateCache.get(candidate)
      if (cached === undefined) {
        const rowCache: OpCache[] = []
        const vector = forward(modelPlan, weights, row.rows, row.n, rowCache)
        cached = { vector, cache: rowCache }
        if (candidateCache.size < candidates.length) candidateCache.set(candidate, cached)
      }
      vectors.set(cached.vector, j * size)
      rowCaches.push(cached.cache)
    } else {
      const rowCache: OpCache[] = []
      vectors.set(forward(modelPlan, weights, row.rows, row.n, rowCache), j * size)
      rowCaches.push(rowCache)
    }
  }
  const scores = scoreRows(query, vectors, candidates.length, size)
  const right = rightPositions(example.gold.length)
  const { loss, dLogits } = headTrainOpFor(head).loss(head, scores, right, example.n)
  if (gradients === undefined || caches === undefined) return loss
  const { grads, scale } = gradients
  const { dQuery, dTable } = scoreBackward(query, vectors, candidates.length, size, scaled(dLogits, scale))
  backwardWalk(modelPlan, weights, caches, dQuery, example.n, grads)
  for (let j = 0; j < candidates.length; j++) {
    const candidate = candidates[j]!
    const row = table.rows[candidate]
    const rowCache = rowCaches[j]
    if (row === undefined || rowCache === undefined) throw new Error(`candidate ${j} has no forward cache`)
    backwardWalk(modelPlan, weights, rowCache, dTable.subarray(j * size, (j + 1) * size), row.n, grads)
  }
  return loss
}

/** A retrieve head's loss on one example against the given candidate rows, forward only. */
export function candidateLoss(
  modelPlan: ModelPlan,
  weights: Float32Array,
  example: PreparedExample,
  retrieval: Retrieval,
): number {
  return retrieveLoss(modelPlan, weights, example, retrieval)
}

/**
 * The head's loss averaged over the examples, forward only. A retrieve head needs `table` and scores every example
 * against the whole table, its rows encoded once.
 */
export function meanLoss(
  modelPlan: ModelPlan,
  weights: Float32Array,
  examples: readonly PreparedExample[],
  table?: PreparedTable,
): number {
  const { head } = modelPlan.definition
  const headOp = headTrainOpFor(head)
  const scratch = createForwardScratch(modelPlan)
  const outWidth = modelPlan.outWidth
  let vectors: Float32Array | undefined
  let scoreBuf: Float32Array | undefined
  const rowCount = table?.rows.length ?? 0
  if (table !== undefined) {
    vectors = new Float32Array(rowCount * outWidth)
    scoreBuf = new Float32Array(rowCount)
    for (let r = 0; r < rowCount; r++) {
      const row = table.rows[r]!
      const encoded = forward(modelPlan, weights, row.rows, row.n, undefined, undefined, scratch)
      vectors.set(encoded.subarray(0, outWidth), r * outWidth)
    }
  }
  let total = 0
  for (let i = 0; i < examples.length; i++) {
    const example = examples[i]!
    const logits = forward(modelPlan, weights, example.rows, example.n, undefined, undefined, scratch)
    if (vectors !== undefined && scoreBuf !== undefined) {
      const scores = scoreRows(logits, vectors, rowCount, outWidth, scoreBuf)
      total +=
        head.kind === 'retrieve'
          ? retrieveLossOnly(scores, rowCount, example.gold)
          : headOp.loss(head, scores, example.gold, example.n).loss
    } else {
      total += headOp.loss(head, logits, example.gold, example.n).loss
    }
  }
  return total / examples.length
}

/** The default dev scorer: minus the mean dev loss of the weights it is given (quantized ones, in `train`). */
export function devLossScorer(modelPlan: ModelPlan, dev: readonly PreparedExample[], table?: PreparedTable): DevScorer {
  return ({ weights }) => {
    const loss = meanLoss(modelPlan, weights, dev, table)
    // A loss that overflowed is the worst score there is, not a scorer error.
    return Number.isFinite(loss) ? -loss : Number.NEGATIVE_INFINITY
  }
}

export function shuffle(order: number[], random: Random): void {
  for (let index = order.length - 1; index > 0; index--) {
    const other = Math.floor(random() * (index + 1))
    const value = order[index] ?? 0
    order[index] = order[other] ?? 0
    order[other] = value
  }
}

/** `DEFINE_TRAIN_INVALID` for options `defineEval` would refuse, `DATA_SET_TOO_SMALL` for an empty train or dev set. */
function checkOptions(options: TrainOptions, data: TrainData, retrieve: boolean): void {
  checkTrain(options, retrieve)
  for (const set of ['train', 'dev'] as const) {
    if (data[set].length === 0) throw engineError('DATA_SET_TOO_SMALL', `cannot train: the ${set} set has no examples`)
  }
}

function allFinite(values: Float32Array): boolean {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i]!)) return false
  }
  return true
}

interface RunContext {
  readonly plan: ModelPlan
  readonly train: readonly PreparedExample[]
  readonly options: TrainOptions
  readonly score: DevScorer
  readonly table?: PreparedTable
  /** Every input a step can run: the train examples and, for a retrieve head, the table rows. */
  readonly inputs: readonly Omit<PreparedExample, 'gold'>[]
}

async function runSeed(context: RunContext, seed: number, deadline: number): Promise<SeedRun> {
  const { plan: modelPlan, train: examples, options, inputs } = context
  const started = performance.now()
  const random = createRandom(seed)
  const master = initWeights(modelPlan, random)
  // The weights a step can move, as `from, end` pairs. The steps skip every other weight, which stays zero.
  const live = liveRanges(modelPlan, inputs, master)
  const quantized = new Float32Array(modelPlan.size)
  const grads = new Float32Array(modelPlan.size)
  const adam = createAdam(modelPlan.size)
  const total = options.epochs * Math.ceil(examples.length / options.batch)
  const quant = modelPlan.definition.quant
  const qatFrom = quant === undefined ? Number.POSITIVE_INFINITY : Math.round(quant.qatFrom * total)
  const order = examples.map((_, index) => index)
  const firstOp = modelPlan.ops[0]
  const embedTable = firstOp?.spec.kind === 'embed' ? firstOp.tensors[0] : undefined
  const touched = embedTable !== undefined ? createTouchedRows(embedTable.shape[0] ?? 0) : undefined
  const tableOffset = embedTable?.offset ?? 0
  const tableEnd = embedTable !== undefined ? tableOffset + embedTable.length : 0
  const embedSize = firstOp?.outWidth ?? 0
  const candidateCache = context.table !== undefined ? new Map<number, CachedCandidate>() : undefined
  let gradsDirty = false

  let step = 0
  let epoch = 0
  let divergedAt: number | undefined
  let best: TrainCheckpoint | undefined
  let last: TrainCheckpoint | undefined
  let stoppedBy: SeedRun['stoppedBy'] = 'epochs'

  const checkpoint = async (): Promise<void> => {
    // Weights past a divergence are never scored, quantized or kept: they cannot be written to a file, so `last`
    // stays the last checkpoint with finite weights.
    if (!allFinite(master)) {
      divergedAt ??= step
      return
    }
    checkSkipped(live, [master, quantized], grads)
    const weights = new Float32Array(modelPlan.size)
    if (quant === undefined) weights.set(master)
    else quantizeInto(modelPlan, master, weights, live)
    const dev = await context.score({ plan: modelPlan, weights: weights.slice() })
    if (dev === Number.NEGATIVE_INFINITY) divergedAt ??= step
    if (typeof dev !== 'number' || Number.isNaN(dev)) {
      throw new TypeError(`the dev scorer returned ${String(dev)} at step ${step}, expected a number`)
    }
    last = { weights, dev, step, epoch }
    if (best === undefined || dev > best.dev) best = last
  }

  training: while (epoch < options.epochs) {
    shuffle(order, random)
    for (let from = 0; from < order.length; from += options.batch) {
      const batchEnd = Math.min(from + options.batch, order.length)
      const batchSize = batchEnd - from
      const invBatch = 1 / batchSize
      // Straight-through QAT: forward and backward on the int6 weights, the step applied to the float weights.
      const current = step >= qatFrom ? quantized : master
      if (current === quantized) quantizeInto(modelPlan, master, quantized, live)
      if (gradsDirty) {
        if (touched !== undefined) {
          const { list, seen } = touched
          const touchedCount = touched.count
          for (let i = 0; i < touchedCount; i++) {
            const row = list[i]!
            seen[row] = 0
            const at = tableOffset + row * embedSize
            for (let o = 0; o < embedSize; o++) grads[at + o] = 0
          }
          touched.count = 0
          grads.fill(0, tableEnd, modelPlan.size)
        } else {
          for (let k = 0; k < live.length; k += 2) grads.fill(0, live[k], live[k + 1])
        }
      }
      gradsDirty = true
      candidateCache?.clear()
      let loss = 0
      const previousTouched = touched !== undefined ? setTouchedRows(touched) : undefined
      try {
        const { table } = context
        const gradients = { grads, scale: invBatch }
        for (let b = from; b < batchEnd; b++) {
          const example = examples[order[b]!]
          if (example === undefined) continue
          if (table !== undefined) {
            const retrieval = {
              table,
              candidates: sampleCandidates(example.gold, table.rows.length, options.negatives ?? 0, random),
            }
            loss += retrieveLoss(modelPlan, current, example, retrieval, gradients, candidateCache)
          } else {
            loss += lossAndGradients(modelPlan, current, example, grads, invBatch)
          }
        }
      } finally {
        if (touched !== undefined) setTouchedRows(previousTouched)
      }
      if (!Number.isFinite(loss)) divergedAt ??= step
      step++
      // Weights that stopped being finite never come back, so the seed stops here and keeps its earlier checkpoints.
      const rate = scheduledRate(options.learningRate, options.warmup, step, total)
      if (!adamStepChecked(adam, master, grads, step, rate, live)) {
        divergedAt ??= step - 1
        if (from + options.batch >= order.length) epoch++
        break training
      }
      if (step < total && performance.now() >= deadline) {
        stoppedBy = 'budget'
        if (from + options.batch >= order.length) epoch++
        break training
      }
    }
    epoch++
    await checkpoint()
  }
  if (last?.step !== step) await checkpoint()
  if (best === undefined || last === undefined || best.dev === Number.NEGATIVE_INFINITY) {
    throw engineError(
      'TRAIN_DIVERGED',
      `seed ${seed}: the loss stopped being finite at step ${divergedAt ?? step}, and no checkpoint of the seed has finite weights and a finite dev score`,
    )
  }
  const run = { seed, best, last, steps: step, seconds: (performance.now() - started) / 1000, stoppedBy }
  return divergedAt === undefined ? run : { ...run, divergedAt }
}

/**
 * Trains every seed in turn inside the wall-clock budget and returns the best dev checkpoint of the best seed,
 * quantized when the definition has `quant`. `score` judges weights on dev, higher is better; it defaults to minus the
 * mean quantized dev loss. A retrieve head needs `data.table` and `options.negatives`. `onSeed` is called with each
 * seed's run as it finishes, its index in `options.seeds` and the seed count.
 */
export async function train(
  definition: ModelDefinition,
  data: TrainData,
  options: TrainOptions,
  score?: DevScorer,
  onSeed?: (run: SeedRun, index: number, count: number) => void,
): Promise<TrainResult> {
  const started = performance.now()
  const modelPlan = plan(definition)
  const retrieve = modelPlan.definition.head.kind === 'retrieve'
  checkOptions(options, data, retrieve)
  const table = retrieve ? prepareTable(modelPlan, data.table) : undefined
  const trainExamples = prepareExamples(modelPlan, data.train, table)
  const context: RunContext = {
    plan: modelPlan,
    train: trainExamples,
    options,
    score: score ?? devLossScorer(modelPlan, prepareExamples(modelPlan, data.dev, table), table),
    // Any table row can be a candidate, so all of them count as training inputs. Dev inputs get no gradient.
    inputs: table === undefined ? trainExamples : [...trainExamples, ...table.rows],
    ...(table === undefined ? {} : { table }),
  }
  const budgetEnd = started + options.budgetSeconds * 1000
  const runs: SeedRun[] = []
  for (const [index, seed] of options.seeds.entries()) {
    // Each seed gets an equal share of what is left, so time a seed leaves unused passes to the next.
    const now = performance.now()
    const deadline = now + (budgetEnd - now) / (options.seeds.length - index)
    const run = await runSeed(context, seed, deadline)
    runs.push(run)
    onSeed?.(run, index, options.seeds.length)
  }

  let chosen = runs[0]
  for (const run of runs) if (chosen === undefined || run.best.dev > chosen.best.dev) chosen = run
  if (chosen === undefined) throw new Error('train ran no seed')
  return {
    plan: modelPlan,
    weights: chosen.best.weights.slice(),
    seed: chosen.seed,
    checkpoint: chosen.best === chosen.last ? 'last' : 'best',
    steps: chosen.steps,
    seconds: (performance.now() - started) / 1000,
    stoppedBy: runs.some((run) => run.stoppedBy === 'budget') ? 'budget' : 'epochs',
    devBySeed: Object.fromEntries(runs.map((run) => [String(run.seed), run.best.dev])),
    runs,
  }
}
