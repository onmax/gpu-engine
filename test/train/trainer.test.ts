import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vite-plus/test'
import { defineModel, features as f, int6, layers as l } from '../../src/define.ts'
import { tag } from '../../src/heads/tag.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { plan, planTensors } from '../../src/kit/plan.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { scheduledRate } from '../../src/train/adam.ts'
import { lossAndGradients, meanLoss, prepareExamples, train, type PreparedExample } from '../../src/train/trainer.ts'
import type { DevScorer, Example, ModelDefinition, ModelPlan, TrainOptions } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'

// A tag task where a word's label depends on its neighbours: `det` for "the", `object` for the word after "the",
// `subject` for the word before "the" (only biScan or conv sees the next token), `none` otherwise.
const words = ['red', 'blue', 'cat', 'dog', 'sun', 'moon', 'tree', 'rock', 'fish', 'bird', 'road', 'lamp']

function neighbourTask(seed: number, count: number, labels: 'both' | 'previous'): Example[] {
  const random = testRandom(seed)
  return Array.from({ length: count }, () => {
    const tokens: string[] = []
    const length = 4 + Math.floor(random() * 8)
    for (let index = 0; index < length; index++) {
      tokens.push(random() < 0.3 ? 'the' : (words[Math.floor(random() * words.length)] ?? 'red'))
    }
    const gold = tokens.map((word, index) => {
      if (word === 'the') return 'det'
      if (tokens[index - 1] === 'the') return 'object'
      if (labels === 'both' && tokens[index + 1] === 'the') return 'subject'
      return 'none'
    })
    return { input: tokens.join(' '), gold }
  })
}

/** Token accuracy of quantized weights on held-out examples, decoded the way the runtime decodes. */
function accuracy(modelPlan: ModelPlan, weights: Float32Array, examples: readonly Example[]): number {
  const { head } = modelPlan.definition
  if (head.kind !== 'tag') throw new Error('accuracy scores tag heads')
  let right = 0
  let total = 0
  for (const example of examples) {
    const { rows, count } = featurize(modelPlan.definition.input, example.input)
    const labels = tag.decode(head, forward(modelPlan, weights, rows, count), count)
    for (let t = 0; t < count; t++) {
      total++
      if (labels[t] === example.gold[t]) right++
    }
  }
  return right / total
}

function isQuantized(modelPlan: ModelPlan, weights: Float32Array): boolean {
  const again = new Float32Array(weights.length)
  quantizeInto(modelPlan, weights, again)
  return again.every((value, index) => Object.is(value, weights[index]))
}

// The net and options of the M1 milestone script (scripts/milestones.ts), on the same kind of task.
const milestoneModel = defineModel({
  name: 'milestone-tag',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 64, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.conv({ taps: 3 }), l.dense({ size: 16, activation: 'relu' })],
  head: { kind: 'tag', labels: ['det', 'object', 'none'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 20000, macsPerToken: 5000 },
})
const milestoneOptions: TrainOptions = {
  seeds: [1],
  epochs: 40,
  batch: 16,
  learningRate: 0.02,
  warmup: 0.1,
  budgetSeconds: 60,
}

const scanModel = defineModel({
  name: 'scan-tag',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 64, k: 2 })] }),
  net: [l.embed({ size: 12 }), l.conv({ taps: 3 }), l.biScan({ size: 8 }), l.dense({ size: 12, activation: 'relu' })],
  head: { kind: 'tag', labels: ['det', 'object', 'subject', 'none'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 20000, macsPerToken: 5000 },
})

describe('whole-model gradient', () => {
  const tiny: ModelDefinition = {
    name: 'tiny',
    input: f.tokens({ max: 6, rows: [f.shape(), f.hash({ buckets: 5, k: 2 })] }),
    net: [l.embed({ size: 3 }), l.conv({ taps: 3 }), l.biScan({ size: 2 }), l.dense({ size: 3, activation: 'tanh' })],
    head: { kind: 'tag', labels: ['a', 'b', 'c'] },
    budgets: { brotliBytes: 10000, macsPerToken: 10000 },
  }

  it('matches central differences for every weight of embed, conv, biScan, dense and tag', () => {
    const modelPlan = plan(tiny)
    const random = testRandom(11)
    const weights = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.6)
    const [example] = prepareExamples(modelPlan, [
      { input: 'the Cat sat on 3 mats', gold: ['a', 'b', 'c', 'a', 'b', 'c'] },
    ])
    if (!example) throw new Error('one example')
    expect(example.n).toBe(6)
    const grads = new Float32Array(modelPlan.size)
    const loss = lossAndGradients(modelPlan, weights, example, grads)
    expect(loss).toBeCloseTo(meanLoss(modelPlan, weights, [example]), 6)

    const epsilon = 1e-3
    const failures: string[] = []
    for (let k = 0; k < modelPlan.size; k++) {
      const original = weights[k] ?? 0
      weights[k] = original + epsilon
      const up = weights[k] ?? 0
      const lossUp = meanLoss(modelPlan, weights, [example])
      weights[k] = original - epsilon
      const down = weights[k] ?? 0
      const lossDown = meanLoss(modelPlan, weights, [example])
      weights[k] = original
      const numeric = (lossUp - lossDown) / (up - down)
      const analytic = grads[k] ?? 0
      if (!(Math.abs(analytic - numeric) <= 1e-3 + 1e-2 * Math.abs(numeric))) {
        failures.push(`weight ${k}: analytic ${analytic}, numeric ${numeric}`)
      }
    }
    expect(failures).toEqual([])
    // Every op got a gradient: the walk reached embed through the scan.
    for (const op of modelPlan.ops) {
      const reached = op.tensors.some((tensor) =>
        grads.subarray(tensor.offset, tensor.offset + tensor.length).some((value) => value !== 0),
      )
      expect(reached, `op ${op.index} (${op.spec.kind})`).toBe(true)
    }
  })

  it('scales the gradient and adds it into grads', () => {
    const modelPlan = plan(tiny)
    const random = testRandom(5)
    const weights = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.6)
    const examples: PreparedExample[] = prepareExamples(modelPlan, [{ input: 'a b', gold: ['a', 'c'] }])
    const [example] = examples
    if (!example) throw new Error('one example')
    const once = new Float32Array(modelPlan.size)
    lossAndGradients(modelPlan, weights, example, once)
    const twice = new Float32Array(modelPlan.size)
    lossAndGradients(modelPlan, weights, example, twice, 0.5)
    lossAndGradients(modelPlan, weights, example, twice, 0.5)
    for (let k = 0; k < modelPlan.size; k++) expect(twice[k]).toBeCloseTo(once[k] ?? 0, 6)
  })
})

describe('prepareExamples', () => {
  // input.max 2: the third token is cut, and so is its label.
  const short = plan({ ...milestoneModel, input: f.tokens({ max: 2, rows: [f.shape()] }) })

  it('drops the labels of tokens cut at input.max', () => {
    const [example] = prepareExamples(short, [{ input: 'the red cat', gold: ['det', 'object', 'none'] }])
    expect(example?.n).toBe(2)
    expect([...(example?.gold ?? [])]).toEqual([0, 1])
  })

  it.each([
    [
      'more labels than tokens',
      ['det', 'object', 'none', 'none'],
      'DATA_ROW_INVALID: `gold` has 4 labels for 3 tokens',
    ],
    ['an unknown label past input.max', ['det', 'object', 'subject'], 'DATA_LABEL_UNKNOWN: gold[2]'],
  ])('rejects %s in a truncated input', (_name, gold, message) => {
    expect(() => prepareExamples(short, [{ input: 'the red cat', gold }])).toThrow(message)
  })
})

describe('train', () => {
  const heldOutPrevious = neighbourTask(303, 200, 'previous')

  // No wall-clock assert: a shared or slow machine says nothing about the trainer. The test timeout bounds it.
  it('trains the M1 net to >= 0.9 quantized held-out accuracy', async () => {
    const result = await train(
      milestoneModel,
      { train: neighbourTask(101, 400, 'previous'), dev: neighbourTask(202, 100, 'previous') },
      milestoneOptions,
    )
    expect(result.stoppedBy).toBe('epochs')
    expect(result.steps).toBe(40 * 25)
    expect(isQuantized(result.plan, result.weights)).toBe(true)
    expect(accuracy(result.plan, result.weights, heldOutPrevious)).toBeGreaterThanOrEqual(0.9)
  }, 120_000)

  it('trains embed, conv, biScan and dense to >= 0.9 when the label depends on both neighbours', async () => {
    const result = await train(
      scanModel,
      { train: neighbourTask(111, 400, 'both'), dev: neighbourTask(222, 100, 'both') },
      { seeds: [1], epochs: 30, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 60 },
    )
    expect(result.stoppedBy).toBe('epochs')
    expect(accuracy(result.plan, result.weights, neighbourTask(333, 200, 'both'))).toBeGreaterThanOrEqual(0.9)
  }, 120_000)

  it('learns with QAT from the first step, through the straight-through gradient', async () => {
    const result = await train(
      { ...milestoneModel, quant: int6({ qatFrom: 0 }) },
      { train: neighbourTask(101, 400, 'previous'), dev: neighbourTask(202, 100, 'previous') },
      { ...milestoneOptions, epochs: 20 },
    )
    expect(accuracy(result.plan, result.weights, heldOutPrevious)).toBeGreaterThanOrEqual(0.9)
  })

  it('gives identical weight bytes for the same seed', async () => {
    const data = { train: neighbourTask(1, 120, 'previous'), dev: neighbourTask(2, 40, 'previous') }
    const options: TrainOptions = { ...milestoneOptions, seeds: [7, 8], epochs: 6 }
    const first = await train(milestoneModel, data, options)
    const second = await train(milestoneModel, data, options)
    const bytes = (result: typeof first) => encode(toWeightsFile(result.plan, result.weights))
    expect(bytes(second)).toEqual(bytes(first))
    expect(second.devBySeed).toEqual(first.devBySeed)
    expect(second.runs.map((run) => [...run.last.weights])).toEqual(first.runs.map((run) => [...run.last.weights]))
    const other = await train(milestoneModel, data, { ...options, seeds: [9] })
    expect(bytes(other)).not.toEqual(bytes(first))
  })

  it('stops on a 0.2 s budget with stoppedBy budget and still returns a scored checkpoint', async () => {
    const result = await train(
      milestoneModel,
      { train: neighbourTask(101, 400, 'previous'), dev: neighbourTask(202, 100, 'previous') },
      { ...milestoneOptions, seeds: [1, 2], epochs: 1000, budgetSeconds: 0.2 },
    )
    // The step count, not the wall clock, shows the budget stopped it: 1000 epochs would take 25 000 steps.
    expect(result.stoppedBy).toBe('budget')
    expect(result.runs.map((run) => run.stoppedBy)).toEqual(['budget', 'budget'])
    expect(result.steps).toBeLessThan(1000 * 25)
    for (const run of result.runs) expect(run.last.step).toBe(run.steps)
    expect(Object.keys(result.devBySeed)).toEqual(['1', '2'])
    expect(isQuantized(result.plan, result.weights)).toBe(true)
  })

  it('keeps best never worse than last on dev, and best is the highest score the seed reached', async () => {
    const calls: number[] = []
    // A scorer that does not improve monotonically: the dev loss, plus a penalty for late epochs.
    const result = await train(
      milestoneModel,
      { train: neighbourTask(1, 160, 'previous'), dev: neighbourTask(2, 40, 'previous') },
      { ...milestoneOptions, seeds: [3, 4], epochs: 8, learningRate: 0.05 },
      ({ plan: modelPlan, weights }) => {
        const dev = prepareExamples(modelPlan, neighbourTask(2, 40, 'previous'))
        const score = -meanLoss(modelPlan, weights, dev) - (calls.length % 8 >= 5 ? 1 : 0)
        calls.push(score)
        return score
      },
    )
    expect(calls).toHaveLength(16)
    for (const [index, run] of result.runs.entries()) {
      const scores = calls.slice(index * 8, index * 8 + 8)
      expect(run.best.dev).toBe(Math.max(...scores))
      expect(run.last.dev).toBe(scores.at(-1))
      expect(run.best.dev).toBeGreaterThanOrEqual(run.last.dev)
      expect(run.best.epoch).toBeLessThanOrEqual(5)
      expect(run.last.epoch).toBe(8)
    }
    const chosen = result.runs.find((run) => run.seed === result.seed)
    expect(chosen?.best.dev).toBe(Math.max(...result.runs.map((run) => run.best.dev)))
    expect(result.checkpoint).toBe('best')
    expect(result.weights).toEqual(chosen?.best.weights)
    expect(result.devBySeed).toEqual({ '3': result.runs[0]?.best.dev, '4': result.runs[1]?.best.dev })
  })

  it('never reports a float score: the scorer only ever sees quantized weights', async () => {
    let seen = 0
    const result = await train(
      milestoneModel,
      { train: neighbourTask(1, 80, 'previous'), dev: neighbourTask(2, 20, 'previous') },
      { ...milestoneOptions, seeds: [1], epochs: 4 },
      ({ plan: modelPlan, weights }) => {
        expect(isQuantized(modelPlan, weights)).toBe(true)
        seen++
        return seen
      },
    )
    expect(seen).toBe(4)
    expect(result.devBySeed).toEqual({ '1': 4 })
    expect(result.checkpoint).toBe('last')
  })

  it('scores by minus the mean quantized dev loss by default', async () => {
    const dev = neighbourTask(2, 20, 'previous')
    const result = await train(
      milestoneModel,
      { train: neighbourTask(1, 80, 'previous'), dev },
      { ...milestoneOptions, epochs: 3 },
    )
    const loss = meanLoss(result.plan, result.weights, prepareExamples(result.plan, dev))
    expect(result.devBySeed['1']).toBe(-loss)
  })

  it('rejects options it cannot train with, with the code defineEval uses', async () => {
    const data = { train: neighbourTask(1, 4, 'previous'), dev: neighbourTask(2, 4, 'previous') }
    await expect(train(milestoneModel, data, { ...milestoneOptions, seeds: [] })).rejects.toThrow(
      /^DEFINE_TRAIN_INVALID: train.seeds is \[\]/,
    )
    await expect(train(milestoneModel, data, { ...milestoneOptions, warmup: 1 })).rejects.toThrow(
      /^DEFINE_TRAIN_INVALID: train.warmup is 1/,
    )
    await expect(train(milestoneModel, data, { ...milestoneOptions, epochs: Number.NaN })).rejects.toThrow(
      /^DEFINE_TRAIN_INVALID: train.epochs is NaN/,
    )
    await expect(train(milestoneModel, { ...data, dev: [] }, milestoneOptions)).rejects.toThrow(
      /^DATA_SET_TOO_SMALL: cannot train: the dev set has no examples/,
    )
  })

  // A pooled values head on linear layers: the squared error and its gradient grow without bound, so a large learning
  // rate overflows float32 after a few steps instead of saturating.
  const linearModel = defineModel({
    name: 'linear-values',
    input: f.tokens({ max: 8, rows: [f.hash({ buckets: 16, k: 1 })] }),
    net: [l.embed({ size: 4 }), l.dense({ size: 4, activation: 'none' })],
    head: { kind: 'pooled', outputs: 1 },
    budgets: { brotliBytes: 20000, macsPerToken: 5000 },
  })
  const linearData = {
    train: Array.from({ length: 8 }, (_, index) => ({ input: `w${index} x`, gold: [index * 10] })),
    dev: [{ input: 'w1 x', gold: [10] }],
  }

  it('records the step where the loss stopped being finite and keeps the finite checkpoint before it', async () => {
    const options: TrainOptions = { seeds: [1], epochs: 40, batch: 8, learningRate: 1e9, warmup: 0, budgetSeconds: 20 }
    const result = await train(linearModel, linearData, options)
    const [run] = result.runs
    expect(run?.divergedAt).toBeGreaterThan(0)
    expect(run?.steps).toBeLessThan(40)
    expect(result.weights.every((value) => Number.isFinite(value))).toBe(true)
    expect(Number.isFinite(run?.best.dev)).toBe(true)
  })

  it('keeps stepping a bias whose gradient squares past the float32 range', async () => {
    const model = defineModel({
      name: 'huge-target',
      input: f.tokens({ max: 4, rows: [f.hash({ buckets: 4, k: 1 })] }),
      net: [l.embed({ size: 1 })],
      head: { kind: 'pooled', outputs: 1 },
      budgets: { brotliBytes: 20000, macsPerToken: 5000 },
    })
    const bias = planTensors(plan(model)).find((tensor) => tensor.name === '1.pooled.bias')?.offset ?? -1
    const data = { train: [{ input: 'x', gold: [-1e21] }], dev: [{ input: 'x', gold: [-1e21] }] }
    const options: TrainOptions = { seeds: [1], epochs: 4, batch: 1, learningRate: 0.1, warmup: 0, budgetSeconds: 20 }
    const biases: number[] = []
    const result = await train(model, data, options, ({ weights }) => {
      biases.push(weights[bias] ?? Number.NaN)
      return 0
    })
    // One step per epoch. The prediction stays near 0 against a gold of -1e21, so the gradient is about the same at
    // every step and Adam moves the bias, which starts at 0, by the step's rate.
    const rates = [1, 2, 3, 4].map((step) => scheduledRate(0.1, 0, step, 4))
    expect(result.runs[0]?.divergedAt).toBeUndefined()
    expect(biases).toHaveLength(4)
    let expected = 0
    for (const [index, rate] of rates.entries()) {
      expected -= rate
      expect(biases[index], `epoch ${index + 1}`).toBeCloseTo(expected, 6)
    }
  })

  it('throws TRAIN_DIVERGED when no checkpoint of a seed has finite weights', async () => {
    const options: TrainOptions = { seeds: [1], epochs: 2, batch: 8, learningRate: 3e38, warmup: 0, budgetSeconds: 20 }
    await expect(train(linearModel, linearData, options)).rejects.toThrow(
      /^TRAIN_DIVERGED: seed 1: the loss stopped being finite at step \d+, and no checkpoint of the seed has finite weights and a finite dev score$/,
    )
  })
})

/** A scorer that returns `scores` in order, one per call. */
function scripted(scores: readonly number[]): DevScorer {
  let call = 0
  return () => {
    const score = scores[call++]
    if (score === undefined) throw new Error(`scorer called ${call} times, scripted for ${scores.length}`)
    return score
  }
}

describe('a custom dev scorer', () => {
  // One step per epoch: 16 examples in batches of 16, so the checkpoint of epoch `e` is scored at step `e`.
  const data = { train: neighbourTask(1, 16, 'previous'), dev: neighbourTask(2, 4, 'previous') }
  const options: TrainOptions = { ...milestoneOptions, epochs: 3, batch: 16 }

  it('rejects a score that is not a number, naming the step', async () => {
    await expect(train(milestoneModel, data, options, scripted([0, Number.NaN, 0]))).rejects.toThrow(
      new TypeError('the dev scorer returned NaN at step 2, expected a number'),
    )
    // The type says number; a scorer written in JavaScript can still return anything.
    const textScore: Promise<unknown> = Reflect.apply(train, undefined, [milestoneModel, data, options, () => '0.5'])
    await expect(textScore).rejects.toThrow(new TypeError('the dev scorer returned 0.5 at step 1, expected a number'))
  })

  it('awaits a scorer that returns a promise', async () => {
    let calls = 0
    const result = await train(milestoneModel, data, options, async () => ++calls)
    expect(result.runs[0]?.best.dev).toBe(3)
    expect(result.checkpoint).toBe('last')
  })

  it('keeps a minus-infinity checkpoint as last, never as best while the seed has another', async () => {
    const infinity = Number.NEGATIVE_INFINITY
    const result = await train(milestoneModel, data, options, scripted([infinity, -2, infinity]))
    const [run] = result.runs
    expect(run?.best).toMatchObject({ dev: -2, epoch: 2, step: 2 })
    expect(run?.last).toMatchObject({ dev: infinity, epoch: 3, step: 3 })
    expect(result.checkpoint).toBe('best')
    expect(result.weights).toEqual(run?.best.weights)
    expect(result.devBySeed).toEqual({ '1': -2 })
  })

  it('throws TRAIN_DIVERGED for a seed whose every checkpoint scores minus infinity, even after a good seed', async () => {
    const infinity = Number.NEGATIVE_INFINITY
    const scorer = scripted([-1, -1, -1, infinity, infinity, infinity])
    await expect(train(milestoneModel, data, { ...options, seeds: [1, 2] }, scorer)).rejects.toThrow(
      /^TRAIN_DIVERGED: seed 2: .*\bstep 1\b/,
    )
  })

  it('takes the earliest checkpoint on a tie, and the first seed on a tie', async () => {
    const result = await train(milestoneModel, data, { ...options, seeds: [4, 3] }, () => 0.5)
    for (const run of result.runs) expect(run.best).toMatchObject({ dev: 0.5, epoch: 1 })
    expect(result.seed).toBe(4)
    expect(result.checkpoint).toBe('best')
    expect(result.weights).toEqual(result.runs[0]?.best.weights)
  })
})

describe('trainer source', () => {
  const source = readFileSync(new URL('../../src/train/trainer.ts', import.meta.url), 'utf8')

  it('imports the one forward pass from src/kit/forward.ts', () => {
    expect(source).toMatch(/import \{ forward \} from '\.\.\/kit\/forward\.ts'/)
    expect(source).not.toMatch(/function forward\(/)
  })

  it('does no file I/O', () => {
    expect(source).not.toMatch(/from 'node:/)
    for (const file of ['adam.ts', 'trainer.ts']) {
      const text = readFileSync(new URL(`../../src/train/${file}`, import.meta.url), 'utf8')
      expect(text, file).not.toMatch(/node:|readFile|writeFile/)
    }
  })
})
