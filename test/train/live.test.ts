// The trainer skips the embedding rows no training input reaches (SPEC.md section 5, Trainer). These tests hold it to
// a plain loop that fills, quantizes and steps every weight: same weights, scores and steps, bit for bit.

import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { sampleCandidates } from '../../src/heads/retrieve.train.ts'
import { plan } from '../../src/kit/plan.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { embedTrain } from '../../src/layers/embed.train.ts'
import { adamStep, adamStepChecked, createAdam, scheduledRate } from '../../src/train/adam.ts'
import { liveRanges } from '../../src/train/live.ts'
import {
  devLossScorer,
  initWeights,
  lossAndGradients,
  prepareExamples,
  prepareTable,
  shuffle,
  train,
  type TrainData,
} from '../../src/train/trainer.ts'
import type { Example, Head, Layer, ModelDefinition, TrainOptions } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'
import { retrieveModel, retrieveTask } from '../helpers/retrieve-task.ts'

const options: TrainOptions = {
  seeds: [1, 2, 7],
  epochs: 4,
  batch: 8,
  learningRate: 0.02,
  warmup: 0.1,
  budgetSeconds: 600,
  negatives: 3,
}

function model(head: Head, buckets: number, net: readonly Layer[] = []): ModelDefinition {
  return {
    name: 'live',
    input: { kind: 'tokens', max: 8, rows: [{ kind: 'shape' }, { kind: 'hash', buckets, k: 2 }] },
    net: [{ kind: 'embed', size: 6 }, ...net],
    head,
    quant: { kind: 'int6', qatFrom: 0.5 },
    budgets: { brotliBytes: 1e9, macsPerToken: 1e9 },
  }
}

const words = ['red', 'blue', 'cat', 'dog', 'sun', 'moon', 'tree', 'rock']

/** Inputs of four words, with a gold made from each input's words. */
function examples(seed: number, count: number, gold: (tokens: readonly string[]) => Example['gold']): Example[] {
  const random = testRandom(seed)
  return Array.from({ length: count }, () => {
    const tokens = Array.from({ length: 4 }, () => words[Math.floor(random() * words.length)] ?? 'red')
    return { input: tokens.join(' '), gold: gold(tokens) }
  })
}

/** Gold for a tag head: a label per word. */
const byWord = (tokens: readonly string[]) => tokens.map((word) => (/cat|dog/u.test(word) ? 'animal' : 'other'))

/** Gold for a pooled head: one label. */
const hasCat = (tokens: readonly string[]) => (tokens.includes('cat') ? 'yes' : 'no')

/** One seed trained by visiting every weight at every step, with the default dev scorer after each epoch. */
async function trainEveryWeight(definition: ModelDefinition, data: TrainData, seed: number) {
  const modelPlan = plan(definition)
  const { quant } = modelPlan.definition
  const table = definition.head.kind === 'retrieve' ? prepareTable(modelPlan, data.table) : undefined
  const prepared = prepareExamples(modelPlan, data.train, table)
  const score = devLossScorer(modelPlan, prepareExamples(modelPlan, data.dev, table), table)
  const random = createRandom(seed)
  const master = initWeights(modelPlan, random)
  const adam = createAdam(modelPlan.size)
  const order = prepared.map((_, index) => index)
  const total = options.epochs * Math.ceil(prepared.length / options.batch)
  const qatFrom = quant === undefined ? Infinity : Math.round(quant.qatFrom * total)
  const checkpoints: { weights: Float32Array; dev: number; step: number }[] = []
  let step = 0
  for (let epoch = 0; epoch < options.epochs; epoch++) {
    shuffle(order, random)
    for (let from = 0; from < order.length; from += options.batch) {
      const batch = order.slice(from, from + options.batch)
      const current = master.slice()
      if (step >= qatFrom) quantizeInto(modelPlan, master, current)
      const grads = new Float32Array(modelPlan.size)
      for (const index of batch) {
        const example = prepared[index]
        if (example === undefined) throw new Error('no example')
        const retrieval = table && {
          table,
          candidates: sampleCandidates(example.gold, table.rows.length, options.negatives ?? 0, random),
        }
        lossAndGradients(modelPlan, current, example, grads, 1 / batch.length, retrieval)
      }
      step++
      adamStep(adam, master, grads, step, scheduledRate(options.learningRate, options.warmup, step, total))
    }
    const weights = master.slice()
    if (quant !== undefined) quantizeInto(modelPlan, master, weights)
    checkpoints.push({ weights, dev: await score({ plan: modelPlan, weights }), step })
  }
  return checkpoints
}

function bits(weights: Float32Array | undefined): Uint32Array {
  if (weights === undefined) throw new Error('no weights')
  return new Uint32Array(weights.slice().buffer)
}

/** Trains every seed and holds each run's checkpoints to the plain loop's. */
async function expectSameAsEveryWeight(definition: ModelDefinition, data: TrainData): Promise<void> {
  const result = await train(definition, data, options)
  expect(result.runs).toHaveLength(options.seeds.length)
  for (const run of result.runs) {
    const checkpoints = await trainEveryWeight(definition, data, run.seed)
    const last = checkpoints.at(-1)
    const best = checkpoints.reduce((a, b) => (b.dev > a.dev ? b : a))
    expect(run.steps).toBe(last?.step)
    for (const [kept, expected] of [
      [run.last, last],
      [run.best, best],
    ] as const) {
      expect({ dev: kept.dev, step: kept.step }).toEqual({ dev: expected?.dev, step: expected?.step })
      expect(bits(kept.weights)).toEqual(bits(expected?.weights))
    }
  }
}

describe('live ranges', () => {
  // 13 shape rows and 8 hash buckets: the table is [21, 6] at 0, then every other weight.
  const modelPlan = plan(model({ kind: 'pooled', labels: ['a', 'b'] }, 8))
  const slots = modelPlan.slots
  const zeros = new Float32Array(modelPlan.size)

  it('covers the reached table rows and every weight after the table', () => {
    const rows = new Int32Array(2 * slots).fill(-1)
    rows.set([3, 4, 7])
    // The second token is past `n`, so row 9 is not reached.
    rows[slots] = 9
    expect(modelPlan.rows).toBe(21)
    expect([...liveRanges(modelPlan, [{ rows, n: 1 }], zeros)]).toEqual([18, 30, 42, 48, 126, modelPlan.size])
  })

  it('covers a row no input reaches when one of its weights does not start at zero', () => {
    const rows = new Int32Array(slots).fill(-1)
    rows[0] = 3
    for (const start of [1e-45, -0.1, Number.NaN]) {
      const weights = zeros.slice()
      // The last weight of row 7 and the first of row 9.
      weights[47] = start
      weights[54] = start
      expect([...liveRanges(modelPlan, [{ rows, n: 1 }], weights)]).toEqual([
        18,
        24,
        42,
        48,
        54,
        60,
        126,
        modelPlan.size,
      ])
    }
  })

  it('is one range when every row is reached, and leaves the table out when none is', () => {
    const rows = Int32Array.from({ length: Math.ceil(21 / slots) * slots }, (_, row) => (row < 21 ? row : -1))
    expect([...liveRanges(modelPlan, [{ rows, n: rows.length / slots }], zeros)]).toEqual([0, modelPlan.size])
    expect([...liveRanges(modelPlan, [], zeros)]).toEqual([126, modelPlan.size])
  })

  it('joins a reached last row to the weights after the table', () => {
    const rows = new Int32Array(slots).fill(20)
    expect([...liveRanges(modelPlan, [{ rows, n: 1 }], zeros)]).toEqual([120, modelPlan.size])
  })

  it('keeps offsets past 2^31, which a table of 2^12 buckets and size 2^20 reaches', () => {
    const size = 2 ** 20
    const large = plan({
      ...model({ kind: 'pooled', labels: ['a', 'b'] }, 2 ** 12),
      net: [{ kind: 'embed', size }],
    })
    const from = (large.rows - 2) * size
    expect(from).toBeGreaterThan(2 ** 31)
    // Weights without the memory: zero in the last row but one, 1 everywhere else.
    const weights = new Proxy<ArrayLike<number>>([], {
      get: (_, key) => (Number(key) >= from && Number(key) < from + size ? 0 : 1),
    })
    expect([...liveRanges(large, [], weights)]).toEqual([0, from, from + size, large.size])
  })

  it('gives the full result of quantizeInto and adamStepChecked, also when a range spans tensors', () => {
    const rows = new Int32Array(2 * slots).fill(-1)
    rows.set([3, 4, 20])
    const live = liveRanges(modelPlan, [{ rows, n: 1 }], zeros)
    const random = testRandom(4)
    const full = new Float32Array(modelPlan.size)
    const grads = new Float32Array(modelPlan.size)
    for (let k = 0; k < live.length; k += 2) {
      for (let index = live[k] ?? 0; index < (live[k + 1] ?? 0); index++) {
        full[index] = random() * 2 - 1
        grads[index] = random() * 2 - 1
      }
    }
    const ranged = full.slice()
    const [a, b] = [createAdam(modelPlan.size), createAdam(modelPlan.size)]
    for (let step = 1; step <= 3; step++) {
      expect(adamStepChecked(a, full, grads, step, 0.1)).toBe(true)
      expect(adamStepChecked(b, ranged, grads, step, 0.1, live)).toBe(true)
    }
    expect(bits(ranged)).toEqual(bits(full))
    expect(b).toEqual(a)
    const [target, rangedTarget] = [new Float32Array(modelPlan.size), new Float32Array(modelPlan.size)]
    quantizeInto(modelPlan, full, target)
    quantizeInto(modelPlan, ranged, rangedTarget, live)
    expect(bits(rangedTarget)).toEqual(bits(target))
  })
})

describe('training over live ranges equals training over every weight', () => {
  const tagHead: Head = { kind: 'tag', labels: ['animal', 'other'] }
  const deep: readonly Layer[] = [
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 3 },
    { kind: 'dense', size: 4, activation: 'relu' },
  ]

  it('for a tag head whose buckets are mostly unreached', async () => {
    await expectSameAsEveryWeight(model(tagHead, 512, deep), {
      train: examples(1, 30, byWord),
      dev: examples(2, 10, byWord),
    })
  })

  it('for a tag head whose hashed words all collide, so every bucket is reached', async () => {
    await expectSameAsEveryWeight(model(tagHead, 2, deep), {
      train: examples(1, 30, byWord),
      dev: examples(2, 10, byWord),
    })
  })

  it('for a pooled head, with and without quantization', async () => {
    const data = { train: examples(3, 30, hasCat), dev: examples(4, 10, hasCat) }
    const quantized = model({ kind: 'pooled', labels: ['yes', 'no'] }, 512)
    const { quant: _, ...float } = quantized
    await expectSameAsEveryWeight(quantized, data)
    await expectSameAsEveryWeight(float, data)
  })

  it('for a retrieve head, whose candidates move rows no query reaches', async () => {
    const task = retrieveTask()
    const { table } = task
    // Gold is always one of the first three rows, so the other rows train only as candidates.
    const first = task.queries(300, 5, ['please']).filter(({ gold }) => /^row-[0-2]$/u.test(String(gold[0])))
    const data = { train: first.slice(0, 24), dev: task.queries(10, 6, ['now']), table }
    await expectSameAsEveryWeight(retrieveModel, data)

    const modelPlan = plan(retrieveModel)
    const queries = prepareExamples(modelPlan, data.train, prepareTable(modelPlan, table))
    const queriesOnly = liveRanges(modelPlan, queries, new Float32Array(modelPlan.size))
    const { weights } = await train(retrieveModel, data, options)
    // The gaps between the queries' ranges hold weights that did move, through a table row.
    let moved = 0
    for (let k = 1; k + 1 < queriesOnly.length; k += 2) {
      moved += weights.subarray(queriesOnly[k], queriesOnly[k + 1]).filter((value) => value !== 0).length
    }
    expect(moved).toBeGreaterThan(0)
  })

  it('leaves a row only a dev input reaches at zero, and scores that input the same', async () => {
    const definition = model(tagHead, 4096)
    const unseen: Example = { input: 'zebra quartz', gold: ['animal', 'other'] }
    const data = { train: examples(1, 30, byWord), dev: [unseen] }
    await expectSameAsEveryWeight(definition, data)

    const modelPlan = plan(definition)
    const { weights } = await train(definition, data, options)
    const [dev] = prepareExamples(modelPlan, [unseen])
    const live = liveRanges(modelPlan, prepareExamples(modelPlan, data.train), new Float32Array(modelPlan.size))
    const isLive = (at: number) => live.some((from, k) => k % 2 === 0 && from <= at && at < (live[k + 1] ?? 0))
    const untrained = [...(dev?.rows ?? [])].filter((row) => row >= 0 && !isLive(row * 6))
    expect(untrained.length).toBeGreaterThan(0)
    for (const row of untrained) expect([...weights.subarray(row * 6, row * 6 + 6)]).toEqual([0, 0, 0, 0, 0, 0])
  })
})

describe('what the skip rests on', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  const original = { ...embedTrain }
  const definition = model({ kind: 'pooled', labels: ['yes', 'no'] }, 512)
  const { quant: _, ...float } = definition
  const data = { train: examples(3, 30, hasCat), dev: examples(4, 10, hasCat) }

  it('trains the same as every weight when the embed table does not start at zero', async () => {
    vi.spyOn(embedTrain, 'init').mockImplementation((op, w, random) => {
      original.init(op, w, random)
      const { offset, length } = op.tensors[0] ?? { offset: 0, length: 0 }
      // Every other row, and larger than what training reaches, so an unreached row sets the tensor's scale.
      for (let k = 0; k < length; k++) if (Math.floor(k / 6) % 2 === 1) w[offset + k] = (random() * 2 - 1) * 9
    })
    await expectSameAsEveryWeight(definition, data)
    await expectSameAsEveryWeight(float, data)
  })

  /** Trains with an `embed` backward pass that also writes to the last table row, which no input reaches. */
  async function trainWritingLastRow(write: (w: Float32Array, grads: Float32Array, at: number) => void, qatFrom = 0.5) {
    vi.spyOn(embedTrain, 'backward').mockImplementation((op, w, grads, cache, dy, n) => {
      const { offset, length } = op.tensors[0] ?? { offset: 0, length: 0 }
      write(w, grads, offset + length - 1)
      return original.backward(op, w, grads, cache, dy, n)
    })
    return await train({ ...definition, quant: { kind: 'int6', qatFrom } }, data, options)
  }

  it('throws when a skipped weight gets a gradient or moves, instead of returning wrong weights', async () => {
    const message = 'the trainer skipped weight'
    await expect(trainWritingLastRow((_w, grads, at) => (grads[at] = 1e-30))).rejects.toThrow(message)
    await expect(trainWritingLastRow((w, _grads, at) => (w[at] = 1e-30))).rejects.toThrow(message)
    // Every step runs on the quantized weights, so the write lands in those.
    await expect(trainWritingLastRow((w, _grads, at) => (w[at] = 1e-30), 0)).rejects.toThrow(message)
    await expect(trainWritingLastRow(() => undefined)).resolves.toBeDefined()
  })

  it('still reports a learning rate that overflows as a divergence', async () => {
    const diverging = train(definition, data, { ...options, learningRate: 1e308, warmup: 0.9 })
    await expect(diverging).rejects.toMatchObject({ diagnostic: { code: 'TRAIN_DIVERGED' } })
  })
})
