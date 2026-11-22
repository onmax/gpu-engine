import { describe, expect, it } from 'vite-plus/test'
import { features } from '../../src/define.ts'
import { featurize, rowLayout } from '../../src/kit/featurize.ts'
import { embed } from '../../src/layers/embed.ts'
import { embedTrain } from '../../src/layers/embed.train.ts'
import { dense } from '../../src/layers/dense.ts'
import { denseTrain } from '../../src/layers/dense.train.ts'
import type { EmbedLayer } from '../../src/types.ts'
import { gradcheck, planOp, testRandom } from '../helpers/gradcheck.ts'

// 5 slots over 20 rows: shape (rows 0 to 12, slots 0 and 1), hash (rows 13 to 18, slots 2 and 3), flag (row 19, slot 4).
const input = features.tokens({
  max: 8,
  rows: [features.shape(), features.hash({ buckets: 6, k: 2 }), features.flag({ name: 'name' })],
})
const layout = rowLayout(input)
const layer = (size: number): EmbedLayer => ({ kind: 'embed', size })

describe('embed backward pass', () => {
  it('matches central differences with empty slots and rows repeated within and across tokens', () => {
    // Token 0 repeats row 15 in its two hash slots; tokens 0 and 1 share rows 2 and 15; token 2 is all empty.
    const rows = Int32Array.from([2, 8, 15, 15, -1, 2, 9, 15, 13, 19, -1, -1, -1, -1, -1, 0, 12, 18, 14, -1])
    const result = gradcheck({ forward: embed, train: embedTrain }, layer(4), {
      inWidth: layout.slots,
      n: 4,
      layout,
      input: rows,
    })
    expect(result).toEqual({ weights: 20 * 4 + 4, inputs: 0 })
  })

  it('matches on featurizer rows, where a repeated word repeats every row', () => {
    const featured = featurize(input, {
      text: 'the Cat saw the cat',
      flags: { name: [false, true, false, false, true] },
    })
    expect(featured.count).toBe(5)
    expect(featured.rows.includes(-1)).toBe(true)
    const result = gradcheck({ forward: embed, train: embedTrain }, layer(3), {
      inWidth: layout.slots,
      n: featured.count,
      layout,
      input: featured.rows,
    })
    expect(result).toEqual({ weights: 20 * 3 + 3, inputs: 0 })
  })

  it('matches for one token with a single output', () => {
    const rows = Int32Array.from([5, 10, 16, 17, 19])
    const result = gradcheck({ forward: embed, train: embedTrain }, layer(1), {
      inWidth: layout.slots,
      n: 1,
      layout,
      input: rows,
    })
    expect(result).toEqual({ weights: 21, inputs: 0 })
  })
})

describe('embed forward pass', () => {
  it('plans a [rows, size] table and a bias, with slots * size multiply-adds per token', () => {
    const { op, size } = planOp(layer(3), layout.slots, { layout })
    expect(op.inWidth).toBe(5)
    expect(op.outWidth).toBe(3)
    expect(op.macs).toBe(15)
    expect(op.tensors.map(({ name, shape, offset, length }) => ({ name, shape, offset, length }))).toEqual([
      { name: '0.embed.table', shape: [20, 3], offset: 0, length: 60 },
      { name: '0.embed.bias', shape: [3], offset: 60, length: 3 },
    ])
    expect(size).toBe(63)
  })

  it('adds the bias and one table row per filled slot, skipping empty slots', () => {
    const tiny = { slots: 2, rows: 3, blocks: [] }
    const { op } = planOp(layer(2), 2, { layout: tiny })
    // table rows [1, 2], [10, 20], [100, 200]; bias [0.5, -0.5]
    const w = Float32Array.from([1, 2, 10, 20, 100, 200, 0.5, -0.5])
    const rows = Int32Array.from([0, 2, -1, 1, 1, 1, -1, -1])
    expect([...embed.forward(op, w, rows, 4)]).toEqual([101.5, 201.5, 10.5, 19.5, 20.5, 39.5, 0.5, -0.5])
  })

  it('treats a row outside the table as empty', () => {
    const tiny = { slots: 1, rows: 2, blocks: [] }
    const { op } = planOp(layer(1), 1, { layout: tiny })
    const w = Float32Array.from([1, 2, 0.25])
    expect([...embed.forward(op, w, Int32Array.from([1, 2, 7]), 3)]).toEqual([2.25, 0.25, 0.25])
  })
})

describe('embed init', () => {
  it('starts the table at zero, so a row no token reaches adds nothing, and the bias uniform in +-0.1', () => {
    const { op, size } = planOp(layer(4), layout.slots, { layout })
    const w = new Float32Array(size).fill(Number.NaN)
    embedTrain.init(op, w, testRandom(3))
    const [table, bias] = op.tensors
    if (!table || !bias) throw new Error('embed plans a table and a bias')
    expect(w.subarray(table.offset, table.offset + table.length).every((value) => value === 0)).toBe(true)
    const biases = [...w.subarray(bias.offset, bias.offset + bias.length)]
    expect(biases.every((value) => Math.abs(value) <= 0.1)).toBe(true)
    expect(new Set(biases).size).toBe(biases.length)
  })

  it('draws the bias from the seed, so one seed gives the same weights', () => {
    const { op, size } = planOp(layer(4), layout.slots, { layout })
    const a = new Float32Array(size)
    const b = new Float32Array(size)
    embedTrain.init(op, a, testRandom(5))
    embedTrain.init(op, b, testRandom(5))
    expect([...a]).toEqual([...b])
  })

  it('gives a relu dense after it a gradient: a nonzero bias moves the activations off the kink', () => {
    const { op: embedOp, size: embedSize } = planOp(layer(4), layout.slots, { layout })
    const { op: denseOp, size } = planOp({ kind: 'dense', size: 3, activation: 'relu' }, 4, { offset: embedSize })
    const w = new Float32Array(size)
    embedTrain.init(embedOp, w, testRandom(9))
    denseTrain.init(denseOp, w, testRandom(10))
    const rows = Int32Array.from([2, 8, 15, 16, -1])
    const embedCache = new Map()
    const denseCache = new Map()
    const hidden = embed.forward(embedOp, w, rows, 1, embedCache)
    const out = dense.forward(denseOp, w, hidden, 1, denseCache)
    const grads = new Float32Array(size)
    const dHidden = denseTrain.backward(
      denseOp,
      w,
      grads,
      denseCache,
      out.map(() => 1),
      1,
    )
    if (!dHidden) throw new Error('dense returns an input gradient')
    embedTrain.backward(embedOp, w, grads, embedCache, dHidden, 1)
    const [table] = embedOp.tensors
    if (!table) throw new Error('embed plans a table')
    const tableGrads = grads.subarray(table.offset, table.offset + table.length)
    expect(tableGrads.some((value) => value !== 0)).toBe(true)
  })
})
