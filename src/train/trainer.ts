// The trainer: seeds, epochs, QAT, budget, best and last checkpoints (SPEC.md section 5, Trainer). Owner: T1.
//
// The forward pass is the one in src/kit/forward.ts, the same function the CPU runtime runs. The backward pass walks
// the same plan in reverse with the caches that forward filled, so it is generic over heads: a head only supplies
// `encodeGold` and `loss`. Nothing here touches the file system; checkpoints come back as weights.

import { headTrainOps } from '../heads/train.ts'
import { featurize } from '../kit/featurize.ts'
import { forward } from '../kit/forward.ts'
import type { EncodedGold, HeadTrainOp, OpCache, TrainOp } from '../kit/ops.ts'
import { kindOf, plan } from '../kit/plan.ts'
import { quantizeInto } from '../kit/quant.ts'
import { createRandom } from '../kit/rng.ts'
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
  TrainCheckpoint,
  TrainOptions,
  TrainResult,
} from '../types.ts'
import { adamStep, createAdam, scheduledRate } from './adam.ts'

/** Examples per split for one training run. */
export interface TrainData {
  readonly train: readonly Example[]
  readonly dev: readonly Example[]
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

/** Featurizes every example once and encodes its gold for the head. */
export function prepareExamples(modelPlan: ModelPlan, examples: readonly Example[]): PreparedExample[] {
  const { head, input } = modelPlan.definition
  const headOp = headTrainOpFor(head)
  return examples.map((example) => {
    const { rows, count } = featurize(input, example.input)
    return { rows, n: count, gold: headOp.encodeGold(head, example.gold, count) }
  })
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
): number {
  const { head } = modelPlan.definition
  const caches: OpCache[] = []
  const logits = forward(modelPlan, weights, example.rows, example.n, caches)
  const { loss, dLogits } = headTrainOpFor(head).loss(head, logits, example.gold, example.n)
  let dy: Float32Array | undefined = dLogits
  if (scale !== 1) dy = dLogits.map((value) => value * scale)
  for (let index = modelPlan.ops.length - 1; index >= 0; index--) {
    const op = modelPlan.ops[index]
    const cache = caches[index]
    if (op === undefined || cache === undefined) throw new Error(`op ${index} has no forward cache`)
    if (dy === undefined) throw new Error(`op ${index + 1} returned no input gradient for op ${index}`)
    dy = trainOpFor(op.spec).backward(op, weights, grads, cache, dy, example.n)
  }
  return loss
}

/** The head's loss averaged over the examples, forward only. */
export function meanLoss(modelPlan: ModelPlan, weights: Float32Array, examples: readonly PreparedExample[]): number {
  const { head } = modelPlan.definition
  const headOp = headTrainOpFor(head)
  let total = 0
  for (const example of examples) {
    const logits = forward(modelPlan, weights, example.rows, example.n)
    total += headOp.loss(head, logits, example.gold, example.n).loss
  }
  return total / examples.length
}

/** The default dev scorer: minus the mean dev loss of the weights it is given (quantized ones, in `train`). */
export function devLossScorer(modelPlan: ModelPlan, dev: readonly PreparedExample[]): DevScorer {
  return ({ weights }) => -meanLoss(modelPlan, weights, dev)
}

function shuffle(order: number[], random: Random): void {
  for (let index = order.length - 1; index > 0; index--) {
    const other = Math.floor(random() * (index + 1))
    const value = order[index] ?? 0
    order[index] = order[other] ?? 0
    order[other] = value
  }
}

function checkOptions(options: TrainOptions, data: TrainData): void {
  const problems: string[] = []
  if (options.seeds.length === 0) problems.push('seeds is empty')
  if (!options.seeds.every((seed) => Number.isInteger(seed))) problems.push('every seed must be an integer')
  if (!Number.isInteger(options.epochs) || options.epochs < 1) problems.push('epochs must be a positive integer')
  if (!Number.isInteger(options.batch) || options.batch < 1) problems.push('batch must be a positive integer')
  if (!(options.learningRate > 0)) problems.push('learningRate must be above 0')
  if (!(options.warmup >= 0 && options.warmup < 1)) problems.push('warmup must be from 0 up to, not including, 1')
  if (!(options.budgetSeconds > 0)) problems.push('budgetSeconds must be above 0')
  if (data.train.length === 0) problems.push('the train set is empty')
  if (data.dev.length === 0) problems.push('the dev set is empty')
  if (problems.length > 0) throw new RangeError(`cannot train: ${problems.join('; ')}`)
}

interface RunContext {
  readonly plan: ModelPlan
  readonly train: readonly PreparedExample[]
  readonly options: TrainOptions
  readonly score: DevScorer
}

async function runSeed(context: RunContext, seed: number, deadline: number): Promise<SeedRun> {
  const { plan: modelPlan, train: examples, options } = context
  const started = performance.now()
  const random = createRandom(seed)
  const master = initWeights(modelPlan, random)
  const quantized = new Float32Array(modelPlan.size)
  const grads = new Float32Array(modelPlan.size)
  const adam = createAdam(modelPlan.size)
  const total = options.epochs * Math.ceil(examples.length / options.batch)
  const quant = modelPlan.definition.quant
  const qatFrom = quant === undefined ? Number.POSITIVE_INFINITY : Math.round(quant.qatFrom * total)
  const order = examples.map((_, index) => index)

  let step = 0
  let epoch = 0
  let best: TrainCheckpoint | undefined
  let last: TrainCheckpoint | undefined
  let stoppedBy: SeedRun['stoppedBy'] = 'epochs'

  const checkpoint = async (): Promise<void> => {
    const weights = new Float32Array(modelPlan.size)
    if (quant === undefined) weights.set(master)
    else quantizeInto(modelPlan, master, weights)
    const dev = await context.score({ plan: modelPlan, weights: weights.slice() })
    if (typeof dev !== 'number' || Number.isNaN(dev)) {
      throw new TypeError(`the dev scorer returned ${String(dev)} at step ${step}, expected a number`)
    }
    last = { weights, dev, step, epoch }
    if (best === undefined || dev > best.dev) best = last
  }

  training: while (epoch < options.epochs) {
    shuffle(order, random)
    for (let from = 0; from < order.length; from += options.batch) {
      const batch = order.slice(from, from + options.batch)
      // Straight-through QAT: forward and backward on the int6 weights, the step applied to the float weights.
      const current = step >= qatFrom ? quantized : master
      if (current === quantized) quantizeInto(modelPlan, master, quantized)
      grads.fill(0)
      for (const index of batch) {
        const example = examples[index]
        if (example !== undefined) lossAndGradients(modelPlan, current, example, grads, 1 / batch.length)
      }
      step++
      adamStep(adam, master, grads, step, scheduledRate(options.learningRate, options.warmup, step, total))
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
  if (best === undefined || last === undefined) throw new Error('a run ends with a scored checkpoint')
  return { seed, best, last, steps: step, seconds: (performance.now() - started) / 1000, stoppedBy }
}

/**
 * Trains every seed in turn inside the wall-clock budget and returns the best dev checkpoint of the best seed,
 * quantized when the definition has `quant`. `score` judges weights on dev, higher is better; it defaults to minus the
 * mean quantized dev loss.
 */
export async function train(
  definition: ModelDefinition,
  data: TrainData,
  options: TrainOptions,
  score?: DevScorer,
): Promise<TrainResult> {
  checkOptions(options, data)
  const started = performance.now()
  const modelPlan = plan(definition)
  const trainExamples = prepareExamples(modelPlan, data.train)
  const context: RunContext = {
    plan: modelPlan,
    train: trainExamples,
    options,
    score: score ?? devLossScorer(modelPlan, prepareExamples(modelPlan, data.dev)),
  }
  const budgetEnd = started + options.budgetSeconds * 1000
  const runs: SeedRun[] = []
  for (const [index, seed] of options.seeds.entries()) {
    // Each seed gets an equal share of what is left, so time a seed leaves unused passes to the next.
    const now = performance.now()
    const deadline = now + (budgetEnd - now) / (options.seeds.length - index)
    runs.push(await runSeed(context, seed, deadline))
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
