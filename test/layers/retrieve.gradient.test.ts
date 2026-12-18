import { describe, expect, it } from 'vite-plus/test'
import { features as f, layers as l } from '../../src/define.ts'
import { retrieve, scoreRows } from '../../src/heads/retrieve.ts'
import { retrieveTrain, sampleCandidates, scoreBackward } from '../../src/heads/retrieve.train.ts'
import { plan } from '../../src/kit/plan.ts'
import { candidateLoss, lossAndGradients, meanLoss, prepareExamples, prepareTable } from '../../src/train/trainer.ts'
import type { RetrieveHead, TableRow } from '../../src/types.ts'
import { gradcheck, testRandom } from '../helpers/gradcheck.ts'

const head: RetrieveHead = { kind: 'retrieve', size: 4 }

/** Central difference of `evaluate` in `values[k]`, with the step measured in float32. */
function numeric(values: Float32Array, k: number, evaluate: (shifted: Float32Array) => number, epsilon = 1e-3) {
  const up = values.slice()
  up[k] = (values[k] ?? 0) + epsilon
  const down = values.slice()
  down[k] = (values[k] ?? 0) - epsilon
  return (evaluate(up) - evaluate(down)) / ((up[k] ?? 0) - (down[k] ?? 0))
}

function close(analytic: number, value: number): boolean {
  return Math.abs(analytic - value) <= 1e-3 + 1e-2 * Math.abs(value)
}

describe('retrieve score step backward', () => {
  it.each([
    [1, 1],
    [3, 4],
    [7, 5],
  ])('matches central differences for the query and every row vector with %i rows of size %i', (rows, size) => {
    const random = testRandom(rows * 13 + size)
    const query = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const table = Float32Array.from({ length: rows * size }, () => random() * 2 - 1)
    const r = Float64Array.from({ length: rows }, () => random() * 2 - 1)
    const lossOf = (q: Float32Array, t: Float32Array) => {
      const scores = scoreRows(q, t, rows, size)
      let sum = 0
      for (let k = 0; k < rows; k++) sum += (scores[k] ?? 0) * (r[k] ?? 0)
      return sum
    }
    const { dQuery, dTable } = scoreBackward(query, table, rows, size, r)
    expect(dQuery).toHaveLength(size)
    expect(dTable).toHaveLength(rows * size)
    for (let i = 0; i < size; i++) {
      expect(Math.abs((dQuery[i] ?? 0) - numeric(query, i, (q) => lossOf(q, table)))).toBeLessThanOrEqual(1e-4)
    }
    for (let k = 0; k < rows * size; k++) {
      expect(Math.abs((dTable[k] ?? 0) - numeric(table, k, (t) => lossOf(query, t)))).toBeLessThanOrEqual(1e-4)
    }
  })

  it('scores are dot products stored as float32', () => {
    const scores = scoreRows([1, 2], [3, 4, -1, 0.5], 2, 2)
    expect([...scores]).toEqual([11, 0])
  })
})

describe('retrieve head op backward pass (pool, then linear to size)', () => {
  it.each([
    [5, 3],
    [1, 1],
    [4, 6],
    [3, 0],
  ])('matches central differences for every weight and input with in %i, n %i', (inWidth, n) => {
    expect(gradcheck({ forward: retrieve, train: retrieveTrain }, head, { inWidth, n })).toEqual({
      weights: head.size * 2 * inWidth + head.size,
      inputs: n * inWidth,
    })
  })
})

describe('retrieve loss', () => {
  it.each([
    ['one gold', [1]],
    ['two gold', [0, 3]],
  ] as const)('%s: matches central differences of the scores', (_name, gold) => {
    const random = testRandom(5)
    const scores = Float32Array.from({ length: 5 }, () => random() * 4 - 2)
    const right = Int32Array.from(gold)
    const { dLogits } = retrieveTrain.loss(head, scores, right, 3)
    for (let k = 0; k < scores.length; k++) {
      const value = numeric(scores, k, (shifted) => retrieveTrain.loss(head, shifted, right, 3).loss)
      expect(Math.abs((dLogits[k] ?? 0) - value)).toBeLessThanOrEqual(1e-4)
    }
  })

  it('is log(candidates) for equal scores and one gold, and 0 when every candidate is gold', () => {
    expect(retrieveTrain.loss(head, new Float32Array(4), Int32Array.of(2), 1).loss).toBeCloseTo(Math.log(4), 12)
    expect(retrieveTrain.loss(head, Float32Array.of(1, -2), Int32Array.of(0, 1), 1).loss).toBeCloseTo(0, 12)
  })

  it.each([1e20, -1e20, 3.4028234663852886e38, -3.4028234663852886e38])(
    'is log(candidates / gold) with gradient softmax minus gold softmax for equal scores at %d',
    (value) => {
      const one = retrieveTrain.loss(head, Float32Array.of(value, value), Int32Array.of(0), 1)
      expect(one.loss).toBeCloseTo(Math.log(2), 12)
      expect([...one.dLogits]).toEqual([-0.5, 0.5])
      const two = retrieveTrain.loss(head, Float32Array.of(value, value, value), Int32Array.of(0, 1), 1)
      expect(two.loss).toBeCloseTo(Math.log(3 / 2), 12)
      expect([...two.dLogits]).toEqual([1 / 3 - 1 / 2, 1 / 3 - 1 / 2, 1 / 3].map(Math.fround))
    },
  )

  it('centres the gold sum on its own max when every gold score is far below the highest candidate', () => {
    const scores = Float32Array.of(1e20, 1e20, 3e20)
    const { loss, dLogits } = retrieveTrain.loss(head, scores, Int32Array.of(0, 1), 1)
    expect(loss).toBe((scores[2] ?? 0) - (scores[0] ?? 0) - Math.log(2))
    expect([...dLogits]).toEqual([-0.5, -0.5, 1])
  })

  it('stays finite for large scores', () => {
    const { loss, dLogits } = retrieveTrain.loss(head, Float32Array.of(1000, -1000, 0), Int32Array.of(1), 1)
    expect(loss).toBeCloseTo(2000, 6)
    expect([...dLogits].every(Number.isFinite)).toBe(true)
  })
})

describe('whole-model gradient with a retrieve head, through both towers', () => {
  const definition = {
    name: 'tiny-retrieve',
    input: f.tokens({ max: 6, rows: [f.shape(), f.hash({ buckets: 31, k: 2 })] }),
    net: [l.embed({ size: 3 }), l.conv({ taps: 3 }), l.biScan({ size: 2 }), l.dense({ size: 3, activation: 'tanh' })],
    head,
    budgets: { brotliBytes: 10_000, macsPerToken: 10_000 },
  }
  const table: TableRow[] = [
    { id: 'open', text: 'open a file' },
    { id: 'save', text: 'Save the Document now' },
    { id: 'dark', text: 'toggle dark mode' },
    { id: 'quit', text: 'quit' },
    { id: 'zoom', text: 'zoom in 2x' },
  ]
  const modelPlan = plan(definition)
  const prepared = prepareTable(modelPlan, table)
  const [example] = prepareExamples(modelPlan, [{ input: 'please open my file', gold: ['open', 'save'] }], prepared)
  if (!example) throw new Error('one example')
  const random = testRandom(11)
  const weights = Float32Array.from({ length: modelPlan.size }, () => (random() * 2 - 1) * 0.6)

  it('the trainer reaches every op and matches central differences of the candidate loss for every weight', () => {
    const candidates = sampleCandidates(example.gold, table.length, 2, testRandom(3))
    expect(candidates.slice(0, 2)).toEqual([0, 1])
    expect(candidates).toHaveLength(4)
    const retrieval = { table: prepared, candidates }
    const grads = new Float32Array(modelPlan.size)
    const loss = lossAndGradients(modelPlan, weights, example, grads, 1, retrieval)
    expect(loss).toBeCloseTo(candidateLoss(modelPlan, weights, example, retrieval), 6)
    const failures: string[] = []
    for (let k = 0; k < modelPlan.size; k++) {
      const value = numeric(weights, k, (shifted) => candidateLoss(modelPlan, shifted, example, retrieval))
      if (!close(grads[k] ?? 0, value)) failures.push(`weight ${k}: analytic ${grads[k]}, numeric ${value}`)
    }
    expect(failures).toEqual([])
    for (const op of modelPlan.ops) {
      const reached = op.tensors.some((tensor) =>
        grads.subarray(tensor.offset, tensor.offset + tensor.length).some((value) => value !== 0),
      )
      expect(reached, `op ${op.index} (${op.spec.kind})`).toBe(true)
    }
  })

  it('the row side carries gradient: rows the query never shares a token with still move the embedding table', () => {
    // 'zoom in 2x' shares no token with the query, so its hash rows get gradient only through the row tower.
    const zoom = prepared.rows[4]
    if (!zoom) throw new Error('five rows')
    const queryRows = new Set(example.rows)
    const rowOnly = [...zoom.rows].filter((row) => row >= 13 && !queryRows.has(row))
    expect(rowOnly.length).toBeGreaterThan(0)
    const grads = new Float32Array(modelPlan.size)
    lossAndGradients(modelPlan, weights, example, grads, 1, { table: prepared, candidates: [0, 1, 4] })
    const tableOffset = modelPlan.ops[0]?.tensors[0]?.offset ?? 0
    const moved = rowOnly.some((row) =>
      grads.subarray(tableOffset + row * 3, tableOffset + row * 3 + 3).some((value) => value !== 0),
    )
    expect(moved).toBe(true)
  })

  it('the mean loss over the whole table equals the candidate loss with every row as a candidate', () => {
    const all = { table: prepared, candidates: [0, 1, 2, 3, 4] }
    expect(meanLoss(modelPlan, weights, [example], prepared)).toBeCloseTo(
      candidateLoss(modelPlan, weights, example, all),
      6,
    )
  })
})
