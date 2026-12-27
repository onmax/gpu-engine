import { describe, expect, it } from 'vite-plus/test'
import { pool, poolLinear, tagForward } from '../../src/heads/cpu.ts'
import type { OpCache, TokenSpan } from '../../src/kit/ops.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { biScanForward, convForward, denseForward, embedForward } from '../../src/layers/cpu.ts'
import type {
  BiScanLayer,
  ConvLayer,
  DenseLayer,
  EmbedLayer,
  OpPlan,
  PooledValuesHead,
  TagHead,
} from '../../src/types.ts'
import { planOp } from '../helpers/gradcheck.ts'

const TOKEN_COUNTS = [0, 1, 2, 3, 4, 5, 7, 16, 65] as const
const WIDTHS = [1, 2, 3, 4, 5, 7, 16, 33] as const

function expectBitExact(actual: Float32Array | Int32Array | undefined, expected: Float32Array | Int32Array): void {
  if (actual === undefined) throw new Error('expected typed array, got undefined')
  expect(actual.length).toBe(expected.length)
  for (let i = 0; i < expected.length; i++) {
    if (!Object.is(actual[i], expected[i])) {
      throw new Error(`bit mismatch at index ${i}: actual=${String(actual[i])} expected=${String(expected[i])}`)
    }
  }
}

function randomFloats(length: number, seed: number, scale = 1.2): Float32Array {
  const rng = createRandom(seed)
  const values = new Float32Array(length)
  for (let i = 0; i < length; i++) values[i] = (rng() * 2 - 1) * scale
  return values
}

function randomRows(n: number, slots: number, tableRows: number, seed: number, invalidRate = 0.2): Int32Array {
  const rng = createRandom(seed)
  const rows = new Int32Array(n * slots)
  for (let i = 0; i < rows.length; i++) {
    const r = rng()
    if (r < invalidRate / 2) rows[i] = -1
    else if (r < invalidRate) rows[i] = tableRows + (i % 3)
    else rows[i] = Math.floor(rng() * tableRows)
  }
  return rows
}

function refEmbed(
  op: OpPlan<EmbedLayer>,
  w: Float32Array,
  x: Int32Array,
  n: number,
  out: Float32Array,
  changed: TokenSpan,
): Float32Array {
  const { inWidth: slots, outWidth: size } = op
  const table = op.tensors[0]!.offset
  const bias = op.tensors[1]!.offset
  const rows = op.tensors[0]!.shape[0] ?? 0
  const y = out.slice()
  const sum = new Float64Array(size)
  for (let t = changed.from; t < changed.to; t++) {
    for (let o = 0; o < size; o++) sum[o] = w[bias + o]!
    const xBase = t * slots
    for (let s = 0; s < slots; s++) {
      const row = x[xBase + s]!
      if (row < 0 || row >= rows) continue
      const at = table + row * size
      for (let o = 0; o < size; o++) sum[o] = sum[o]! + w[at + o]!
    }
    const yBase = t * size
    for (let o = 0; o < size; o++) y[yBase + o] = sum[o]!
  }
  return y
}

function refConv(
  op: OpPlan<ConvLayer>,
  w: Float32Array,
  x: Float32Array,
  n: number,
  out: Float32Array,
  changed: TokenSpan,
): Float32Array {
  const width = op.inWidth
  const { taps } = op.spec
  const half = (taps - 1) >> 1
  const kernel = op.tensors[0]!.offset
  const bias = op.tensors[1]!.offset
  const y = out.slice()
  changed.from = Math.max(0, changed.from - half)
  changed.to = Math.min(n, changed.to + half)
  for (let t = changed.from; t < changed.to; t++) {
    const yBase = t * width
    const jStart = t < half ? half - t : 0
    const jEnd = t + taps - half > n ? n + half - t : taps
    for (let i = 0; i < width; i++) {
      let z = w[bias + i]!
      for (let j = jStart; j < jEnd; j++) z += w[kernel + j * width + i]! * x[(t + j - half) * width + i]!
      y[yBase + i] = Math.tanh(z)
    }
  }
  return y
}

function refBiScan(
  op: OpPlan<BiScanLayer>,
  w: Float32Array,
  x: Float32Array,
  n: number,
  out: Float32Array,
  changed: TokenSpan,
): { readonly y: Float32Array; readonly gate: Float32Array; readonly tanh: Float32Array } {
  const { inWidth, outWidth } = op
  const size = op.spec.size
  const y = out.slice()
  const gate = new Float32Array(n * outWidth)
  const squashed = new Float32Array(n * outWidth)
  const { from, to } = changed
  for (let direction = 0; direction < 2; direction++) {
    const start = direction === 0 ? from : n - to
    const settled = direction === 0 ? to : n - from
    const tBase = direction * 4
    const gateWeightBase = op.tensors[tBase]!.offset
    const gateBiasBase = op.tensors[tBase + 1]!.offset
    const candWeightBase = op.tensors[tBase + 2]!.offset
    const candBiasBase = op.tensors[tBase + 3]!.offset
    const column = direction * size
    const at = (step: number): number => (direction === 0 ? step : n - 1 - step) * outWidth + column
    for (let d = 0; d < size; d++) {
      const gateRow = gateWeightBase + d * inWidth
      const candRow = candWeightBase + d * inWidth
      const gBias = w[gateBiasBase + d]!
      const cBias = w[candBiasBase + d]!
      let state = start === 0 ? 0 : y[at(start - 1) + d]!
      let step = start
      for (let stop = settled; stop <= n; stop++) {
        const kept = y[at(stop - 1) + d]
        for (; step < stop; step++) {
          const t = direction === 0 ? step : n - 1 - step
          const xRow = t * inWidth
          let zGate = gBias
          let zCandidate = cBias
          for (let i = 0; i < inWidth; i++) {
            const value = x[xRow + i]!
            zGate += w[gateRow + i]! * value
            zCandidate += w[candRow + i]! * value
          }
          const g = Math.fround(1 / (1 + Math.exp(-zGate)))
          const s = Math.fround(Math.tanh(zCandidate))
          const k = t * outWidth + column + d
          gate[k] = g
          squashed[k] = s
          state = Math.fround(g * state + (1 - g) * s)
          y[k] = state
        }
        if (stop > settled && Object.is(state, kept)) break
      }
      if (direction === 0) changed.to = Math.max(changed.to, step)
      else changed.from = Math.min(changed.from, n - step)
    }
  }
  return { y, gate, tanh: squashed }
}

function refLinear(
  op: OpPlan,
  w: Float32Array,
  x: Float32Array,
  out: Float32Array,
  changed: TokenSpan,
  activation: 'none' | 'relu' | 'tanh',
): Float32Array {
  const { inWidth, outWidth } = op
  const weight = op.tensors[0]!.offset
  const bias = op.tensors[1]!.offset
  const y = out.slice()
  for (let t = changed.from; t < changed.to; t++) {
    const xRow = t * inWidth
    const yRow = t * outWidth
    for (let o = 0; o < outWidth; o++) {
      const wRow = weight + o * inWidth
      let z = w[bias + o]!
      for (let i = 0; i < inWidth; i++) z += w[wRow + i]! * x[xRow + i]!
      y[yRow + o] = activation === 'relu' ? (z > 0 ? z : 0) : activation === 'tanh' ? Math.tanh(z) : z
    }
  }
  return y
}

function refPool(
  x: ArrayLike<number>,
  n: number,
  inWidth: number,
): { readonly pooled: Float32Array; readonly argmax: Int32Array } {
  const pooled = new Float32Array(2 * inWidth)
  const argmax = new Int32Array(inWidth).fill(-1)
  if (n === 0) return { pooled, argmax }
  for (let i = 0; i < inWidth; i++) {
    let sum = 0
    let best = 0
    let max = Number.NEGATIVE_INFINITY
    for (let t = 0; t < n; t++) {
      const value = x[t * inWidth + i] ?? 0
      sum += value
      if (value > max) {
        max = value
        best = t
      }
    }
    pooled[i] = sum / n
    pooled[inWidth + i] = max
    argmax[i] = best
  }
  return { pooled, argmax }
}

function refPoolLinear(op: OpPlan, w: Float32Array, x: Float32Array, n: number): Float32Array {
  const { inWidth, outWidth } = op
  const width = 2 * inWidth
  const weight = op.tensors[0]!.offset
  const bias = op.tensors[1]!.offset
  const { pooled } = refPool(x, n, inWidth)
  const logits = new Float32Array(outWidth)
  for (let o = 0; o < outWidth; o++) {
    const wRow = weight + o * width
    let z = w[bias + o]!
    for (let j = 0; j < width; j++) z += w[wRow + j]! * pooled[j]!
    logits[o] = z
  }
  return logits
}

describe('CPU forward kernels bit-exact parity', () => {
  it('embedForward matches reference bit-for-bit across sizes, widths, slot counts, caches and spans', () => {
    const slotCounts = [1, 2, 3, 4, 5, 6, 8]
    let seed = 1
    for (const slots of slotCounts) {
      for (const size of WIDTHS) {
        const { op, size: weightSize } = planOp<EmbedLayer>({ kind: 'embed', size }, slots, {
          layout: { slots, rows: 11, blocks: [] },
          offset: 7,
        })
        const w = randomFloats(weightSize, seed++)
        for (const n of TOKEN_COUNTS) {
          const rows = randomRows(n, slots, 11, seed++, 0.25)
          const empty = new Float32Array(n * size)
          const expected = refEmbed(op, w, rows, n, empty, { from: 0, to: n })

          const uncached = embedForward(op, w, rows, n, undefined, new Float32Array(n * size))
          expectBitExact(uncached, expected)

          const cache: OpCache = new Map()
          const cached = embedForward(op, w, rows, n, cache)
          expectBitExact(cached, expected)
          expect(cache.get('rows')).toBe(rows)

          if (n >= 4) {
            const sentinel = randomFloats(n * size, seed++, 3)
            const span: TokenSpan = { from: 1, to: n - 1 }
            const refSpan: TokenSpan = { from: span.from, to: span.to }
            const actualPartial = embedForward(op, w, rows, n, undefined, sentinel.slice(), span)
            const expectedPartial = refEmbed(op, w, rows, n, sentinel.slice(), refSpan)
            expectBitExact(actualPartial, expectedPartial)
          }
        }
        // All-invalid rows (active === 0) and all-valid rows (active === slots).
        const allInvalid = new Int32Array(5 * slots).fill(-1)
        expectBitExact(
          embedForward(op, w, allInvalid, 5),
          refEmbed(op, w, allInvalid, 5, new Float32Array(5 * size), { from: 0, to: 5 }),
        )
        const allValid = randomRows(5, slots, 11, seed++, 0)
        expectBitExact(
          embedForward(op, w, allValid, 5),
          refEmbed(op, w, allValid, 5, new Float32Array(5 * size), { from: 0, to: 5 }),
        )
      }
    }
  })

  it('convForward matches reference bit-for-bit across taps 1/3/5/7, sizes, widths, caches and spans', () => {
    let seed = 100
    for (const taps of [1, 3, 5, 7]) {
      for (const width of WIDTHS) {
        const { op, size: weightSize } = planOp<ConvLayer>({ kind: 'conv', taps }, width)
        const w = randomFloats(weightSize, seed++)
        for (const n of TOKEN_COUNTS) {
          const x = randomFloats(n * width, seed++)
          const expected = refConv(op, w, x, n, new Float32Array(n * width), { from: 0, to: n })

          expectBitExact(convForward(op, w, x, n, undefined, new Float32Array(n * width)), expected)

          const cache: OpCache = new Map()
          expectBitExact(convForward(op, w, x, n, cache), expected)
          expect(cache.get('x')).toBe(x)

          if (n >= 5) {
            const sentinel = randomFloats(n * width, seed++, 2)
            const span: TokenSpan = { from: 2, to: n - 2 }
            const refSpan: TokenSpan = { from: span.from, to: span.to }
            const actualPartial = convForward(op, w, x, n, undefined, sentinel.slice(), span)
            const expectedPartial = refConv(op, w, x, n, sentinel.slice(), refSpan)
            expectBitExact(actualPartial, expectedPartial)
            expect(span).toEqual(refSpan)
          }
        }
      }
    }
  })

  it('biScanForward matches reference bit-for-bit across odd/even sizes, widths, caches and incremental spans', () => {
    let seed = 300
    const pairs: readonly (readonly [inWidth: number, size: number])[] = [
      [1, 1],
      [2, 2],
      [3, 3],
      [4, 4],
      [5, 5],
      [7, 7],
      [16, 16],
      [33, 33],
      [5, 16],
      [16, 7],
    ]
    for (const [inWidth, size] of pairs) {
      const { op, size: weightSize } = planOp<BiScanLayer>({ kind: 'biScan', size }, inWidth)
      const w = randomFloats(weightSize, seed++, 0.6)
      for (const n of TOKEN_COUNTS) {
        const x = randomFloats(n * inWidth, seed++)
        const expected = refBiScan(op, w, x, n, new Float32Array(n * op.outWidth), { from: 0, to: n })

        const uncached = biScanForward(op, w, x, n, undefined, new Float32Array(n * op.outWidth))
        expectBitExact(uncached, expected.y)

        const cache: OpCache = new Map()
        const cached = biScanForward(op, w, x, n, cache)
        expectBitExact(cached, expected.y)
        expectBitExact(cache.get('gate'), expected.gate)
        expectBitExact(cache.get('tanh'), expected.tanh)

        // Incremental spans starting from a prior full run's output.
        if (n >= 1) {
          const spans: TokenSpan[] = [
            { from: 0, to: 0 },
            { from: n, to: n },
            { from: Math.floor(n / 2), to: Math.floor(n / 2) },
            { from: 0, to: Math.min(n, 3) },
            { from: Math.max(0, n - 3), to: n },
          ]
          if (n >= 7) {
            spans.push({ from: 2, to: 3 }, { from: 1, to: n - 2 }, { from: 2, to: Math.min(n - 1, 11) })
          }
          for (const initial of spans) {
            const xEdited = x.slice()
            for (let t = initial.from; t < initial.to; t++) {
              for (let i = 0; i < inWidth; i++) xEdited[t * inWidth + i] = -xEdited[t * inWidth + i]! * 0.75 + 0.1
            }
            const actualSpan: TokenSpan = { from: initial.from, to: initial.to }
            const refSpan: TokenSpan = { from: initial.from, to: initial.to }
            const actualOut = biScanForward(op, w, xEdited, n, undefined, expected.y.slice(), actualSpan)
            const expectedOut = refBiScan(op, w, xEdited, n, expected.y.slice(), refSpan).y
            expectBitExact(actualOut, expectedOut)
            expect(actualSpan).toEqual(refSpan)
          }
        }
      }
    }
  })

  it('denseForward matches reference bit-for-bit across relu/tanh/none, sizes, widths, -0 and NaN', () => {
    let seed = 600
    for (const activation of ['none', 'relu', 'tanh'] as const) {
      for (const inWidth of [1, 3, 4, 7, 16, 33]) {
        for (const outWidth of WIDTHS) {
          const { op, size: weightSize } = planOp<DenseLayer>({ kind: 'dense', size: outWidth, activation }, inWidth)
          const w = randomFloats(weightSize, seed++, 0.6)
          for (const n of TOKEN_COUNTS) {
            const x = randomFloats(n * inWidth, seed++)
            const expected = refLinear(op, w, x, new Float32Array(n * outWidth), { from: 0, to: n }, activation)

            expectBitExact(denseForward(op, w, x, n, undefined, new Float32Array(n * outWidth)), expected)

            const cache: OpCache = new Map()
            expectBitExact(denseForward(op, w, x, n, cache), expected)
            expect(cache.get('x')).toBe(x)

            if (n >= 5) {
              const sentinel = randomFloats(n * outWidth, seed++, 2)
              const span: TokenSpan = { from: 1, to: n - 1 }
              expectBitExact(
                denseForward(op, w, x, n, undefined, sentinel.slice(), span),
                refLinear(op, w, x, sentinel.slice(), { from: 1, to: n - 1 }, activation),
              )
            }
          }
        }
      }
    }
    // ReLU turns -0 and NaN into +0 identically across the 4x4 tiled and tail paths.
    const { op, size: weightSize } = planOp<DenseLayer>({ kind: 'dense', size: 5, activation: 'relu' }, 2)
    const w = new Float32Array(weightSize).fill(-0)
    const x = Float32Array.of(-0, -0, Number.NaN, 1, -0, 0, -1, 0, -0, -0)
    expectBitExact(denseForward(op, w, x, 5), refLinear(op, w, x, new Float32Array(25), { from: 0, to: 5 }, 'relu'))
  })

  it('tagForward matches reference bit-for-bit across odd/even sizes, widths and spans', () => {
    let seed = 900
    for (const inWidth of [1, 3, 4, 7, 16, 33]) {
      for (const labelsCount of WIDTHS) {
        const labels = Array.from({ length: labelsCount }, (_, i) => `l${i}`)
        const { op, size: weightSize } = planOp<TagHead>({ kind: 'tag', labels }, inWidth)
        const w = randomFloats(weightSize, seed++, 0.6)
        for (const n of TOKEN_COUNTS) {
          const x = randomFloats(n * inWidth, seed++)
          const expected = refLinear(op, w, x, new Float32Array(n * labelsCount), { from: 0, to: n }, 'none')
          expectBitExact(tagForward(op, w, x, n, undefined, new Float32Array(n * labelsCount)), expected)
          const cache: OpCache = new Map()
          expectBitExact(tagForward(op, w, x, n, cache), expected)
          expect(cache.get('x')).toBe(x)

          if (n >= 5) {
            const sentinel = randomFloats(n * labelsCount, seed++, 2)
            const span: TokenSpan = { from: 1, to: n - 1 }
            expectBitExact(
              tagForward(op, w, x, n, undefined, sentinel.slice(), span),
              refLinear(op, w, x, sentinel.slice(), { from: 1, to: n - 1 }, 'none'),
            )
          }
        }
      }
    }
  })

  it('pool and poolLinear match reference bit-for-bit across odd/even sizes, widths, ties and special floats', () => {
    let seed = 1200
    for (const inWidth of WIDTHS) {
      const { op, size: weightSize } = planOp<PooledValuesHead>({ kind: 'pooled', outputs: 5 }, inWidth)
      const w = randomFloats(weightSize, seed++, 0.6)
      for (const n of TOKEN_COUNTS) {
        const x = randomFloats(n * inWidth, seed++)
        const expectedPool = refPool(x, n, inWidth)
        const actualPool = pool(x, n, inWidth)
        expectBitExact(actualPool.pooled, expectedPool.pooled)
        expectBitExact(actualPool.argmax, expectedPool.argmax)

        // Plain number[] input takes the generic ArrayLike fallback cleanly.
        const arrPool = pool([...x], n, inWidth)
        expectBitExact(arrPool.pooled, expectedPool.pooled)
        expectBitExact(arrPool.argmax, expectedPool.argmax)

        const expectedLogits = refPoolLinear(op, w, x, n)
        expectBitExact(poolLinear(op, w, x, n, undefined, new Float32Array(op.outWidth)), expectedLogits)

        const cache: OpCache = new Map()
        expectBitExact(poolLinear(op, w, x, n, cache), expectedLogits)
        expectBitExact(cache.get('pooled'), expectedPool.pooled)
        expectBitExact(cache.get('argmax'), expectedPool.argmax)
      }
    }

    // Tie-breaking (first max wins), -0, -Infinity, and NaN across tiled (0..3) and tail (4) channels.
    const special = Float32Array.of(
      2,
      -0,
      Number.NEGATIVE_INFINITY,
      Number.NaN,
      3,
      2,
      -0,
      Number.NEGATIVE_INFINITY,
      1,
      3,
      1,
      -0,
      -5,
      1,
      3,
    )
    const actualSpecial = pool(special, 3, 5)
    const expectedSpecial = refPool(special, 3, 5)
    expectBitExact(actualSpecial.pooled, expectedSpecial.pooled)
    expectBitExact(actualSpecial.argmax, expectedSpecial.argmax)
    expect([...actualSpecial.argmax]).toEqual([0, 0, 2, 1, 0])
  })
})
