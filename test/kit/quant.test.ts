import { brotliCompressSync, constants } from 'node:zlib'
import { describe, expect, it } from 'vite-plus/test'
import { BROTLI_BUDGET_FACTOR, plan } from '../../src/kit/plan.ts'
import { int6Level, int6Scale, MAX_INT6_SCALE, quantizeInto } from '../../src/kit/quant.ts'
import { decode, dequantize, encode, toWeightsFile } from '../../src/kit/weights.ts'
import type { CanonicalDefinition } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'

const definition = {
  name: 'quant',
  input: { kind: 'tokens', max: 8, rows: [{ kind: 'flag', name: 'on' }] },
  net: [
    { kind: 'embed', size: 3 },
    { kind: 'dense', size: 2, activation: 'none' },
  ],
  head: { kind: 'tag', labels: ['a', 'b'] },
  quant: { kind: 'int6', qatFrom: 0.5 },
} as const satisfies CanonicalDefinition

describe('int6', () => {
  it('scales by the largest magnitude over 31 and clamps levels to -31..31', () => {
    const values = Float32Array.from([0.5, -3.1, 1.55, 0])
    const scale = int6Scale(values, 0, 4)
    expect(scale).toBe(Math.fround(Math.fround(3.1) / 31))
    expect([...values].map((value) => int6Level(value, scale))).toEqual([5, -31, 16, 0])
    expect(int6Level(10, scale)).toBe(31)
    expect(int6Level(-10, scale)).toBe(-31)
  })

  it('never returns -0, so QAT weights and decoded weights are bitwise equal', () => {
    expect(Object.is(int6Level(-0.001, 1), 0)).toBe(true)
    expect(Object.is(int6Level(-0, 1), 0)).toBe(true)
  })

  it('gives a tensor of zeros scale 0 and level 0', () => {
    expect(int6Scale(new Float32Array(3), 0, 3)).toBe(0)
    expect(int6Level(0, 0)).toBe(0)
  })

  it('rejects a weight that is not finite', () => {
    expect(() => int6Scale(Float32Array.from([1, Number.NaN]), 0, 2)).toThrow('weight 1 is NaN')
  })
})

/** The float32 whose bits are `bits`. */
function float32Bits(bits: number): number {
  const view = new DataView(new ArrayBuffer(4))
  view.setUint32(0, bits)
  return view.getFloat32(0)
}

describe('the largest int6 scale', () => {
  const largest = float32Bits(0x7f7fffff)

  it('is the largest float32 whose 31 times stays finite', () => {
    expect(MAX_INT6_SCALE).toBe(float32Bits(0x7d042107))
    expect(Math.fround(31 * MAX_INT6_SCALE)).toBe(float32Bits(0x7f7ffffe))
    expect(Math.fround(31 * float32Bits(0x7d042108))).toBe(Number.POSITIVE_INFINITY)
  })

  it('caps the scale of a tensor whose largest magnitude is the largest float32, and nothing else', () => {
    expect(Math.fround(largest / 31)).toBe(float32Bits(0x7d042108))
    expect(int6Scale(Float32Array.of(largest), 0, 1)).toBe(MAX_INT6_SCALE)
    expect(int6Scale(Float32Array.of(-largest), 0, 1)).toBe(MAX_INT6_SCALE)
    for (const bits of [0x7f7ffffe, 0x7f7ffffd, 0x7f7f0000, 0x7f000000]) {
      const value = float32Bits(bits)
      expect(int6Scale(Float32Array.of(value), 0, 1)).toBe(Math.fround(value / 31))
      expect(int6Scale(Float32Array.of(-value), 0, 1)).toBe(Math.fround(value / 31))
    }
  })

  it.each([
    ['the largest float32', 0x7f7fffff, 0x7f7ffffe],
    ['one step below', 0x7f7ffffe, 0x7f7ffffe],
    ['two steps below', 0x7f7ffffd, 0x7f7ffffe],
  ])('quantizes %s to a finite weight on the QAT and the file path alike', (_name, bits, expectedBits) => {
    const modelPlan = plan(definition)
    const value = float32Bits(bits)
    const source = Float32Array.from({ length: modelPlan.size }, (_, index) => ((index % 5) - 2) * 0.01)
    source[0] = value
    source[1] = -value
    source[2] = value / 2
    const quantized = new Float32Array(modelPlan.size)
    quantizeInto(modelPlan, source, quantized)
    expect([quantized[0], quantized[1]]).toEqual([float32Bits(expectedBits), -float32Bits(expectedBits)])
    expect(quantized.every(Number.isFinite)).toBe(true)
    const bytes = encode(toWeightsFile(modelPlan, source))
    expect(dequantize(decode(bytes), modelPlan)).toEqual(quantized)
    // Weights QAT already quantized write the same file.
    expect(encode(toWeightsFile(modelPlan, quantized))).toEqual(bytes)
  })
})

describe('quantizeInto', () => {
  it('quantizes each tensor with its own scale, by hand', () => {
    const modelPlan = plan(definition)
    // Tensors: table [1, 3], bias [3], dense weight [2, 3], bias [2], tag weight [2, 2], bias [2]: 3 + 3 + 6 + 2 + 4 + 2.
    expect(modelPlan.size).toBe(20)
    const source = Float32Array.from({ length: 20 }, (_, index) => (index % 2 === 0 ? 1 : -1) * (index + 1) * 0.01)
    const target = new Float32Array(20)
    quantizeInto(modelPlan, source, target)
    // Table 0.01, -0.02, 0.03: levels 10.3, -20.7, 31 round to 10, -21, 31.
    const table = Math.fround(Math.fround(0.03) / 31)
    expect([...target.subarray(0, 3)]).toEqual([10, -21, 31].map((level) => Math.fround(level * table)))
    // Bias -0.04, 0.05, -0.06: levels -20.7, 25.8, -31 round to -21, 26, -31.
    const bias = Math.fround(Math.fround(0.06) / 31)
    expect([...target.subarray(3, 6)]).toEqual([-21, 26, -31].map((level) => Math.fround(level * bias)))
  })

  it('is idempotent and works in place', () => {
    const modelPlan = plan(definition)
    const random = testRandom(3)
    const weights = Float32Array.from({ length: modelPlan.size }, () => random() * 2 - 1)
    const once = new Float32Array(modelPlan.size)
    quantizeInto(modelPlan, weights, once)
    const twice = once.slice()
    quantizeInto(modelPlan, twice, twice)
    expect(twice).toEqual(once)
  })

  it('rejects arrays of the wrong length', () => {
    expect(() => quantizeInto(plan(definition), new Float32Array(3), new Float32Array(20))).toThrow(
      'expected 20 weights',
    )
  })

  it('matches Math.round clamping bitwise on half-integers, -0, extremes, and subnormals', () => {
    const modelPlan = plan(definition)
    const refQuantize = (src: Float32Array): Float32Array => {
      const out = new Float32Array(src.length)
      for (const op of modelPlan.ops) {
        for (const { offset, length } of op.tensors) {
          const scale = int6Scale(src, offset, length)
          for (let i = offset; i < offset + length; i++) {
            const level = int6Level(src[i]!, scale)
            out[i] = level === 0 ? 0 : level * scale
          }
        }
      }
      return out
    }
    const checkBits = (src: Float32Array) => {
      const actual = new Float32Array(src.length)
      quantizeInto(modelPlan, src, actual)
      const expected = refQuantize(src)
      expect(new Uint32Array(actual.buffer)).toEqual(new Uint32Array(expected.buffer))
      const ranged = new Float32Array(src.length)
      quantizeInto(modelPlan, src, ranged, [0, src.length])
      expect(new Uint32Array(ranged.buffer)).toEqual(new Uint32Array(expected.buffer))
    }

    // Half-integers and negative zero at normal scale.
    const halfScale = Math.fround(31 / 31)
    const halves = new Float32Array(modelPlan.size)
    halves[0] = 31 * halfScale
    halves[1] = -0.5 * halfScale
    halves[2] = 0.5 * halfScale
    halves[3] = -0
    halves[4] = -1.5 * halfScale
    halves[5] = 1.5 * halfScale
    halves[6] = -30.5 * halfScale
    halves[7] = 30.5 * halfScale
    halves[8] = -0.001
    halves[9] = 0.001
    halves[10] = -31 * halfScale
    halves[11] = 31 * halfScale
    checkBits(halves)

    // Subnormal scales where largest / 31 underflows and |value / scale| can exceed 31.
    const smallestSub = float32Bits(0x00000001)
    for (const mag of [
      smallestSub,
      15 * smallestSub,
      46 * smallestSub,
      1e-40,
      1e-38,
      1e-37,
      float32Bits(0x007fffff),
      float32Bits(0x00800000),
    ]) {
      const sub = new Float32Array(modelPlan.size)
      sub[0] = mag
      sub[1] = -mag
      sub[2] = -0
      sub[3] = mag * 0.5
      sub[4] = -mag * 0.5
      sub[6] = mag
      sub[7] = -mag * 0.25
      checkBits(sub)
    }

    // Largest float32 and MAX_INT6_SCALE boundary.
    const extreme = new Float32Array(modelPlan.size)
    extreme[0] = float32Bits(0x7f7fffff)
    extreme[1] = -float32Bits(0x7f7fffff)
    extreme[2] = MAX_INT6_SCALE
    extreme[3] = -MAX_INT6_SCALE
    extreme[4] = 0.5 * MAX_INT6_SCALE
    extreme[5] = -0.5 * MAX_INT6_SCALE
    checkBits(extreme)

    // Non-finite weights report the first non-finite index, including across 4-way SIMD lanes.
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      for (const pos of [0, 1, 2, 3, 4, 5, 19]) {
        const broken = new Float32Array(modelPlan.size)
        broken[pos] = bad
        expect(() => quantizeInto(modelPlan, broken, new Float32Array(modelPlan.size))).toThrow(
          `weight ${pos} is ${bad}, not a finite number`,
        )
      }
    }
  })
})

// The measurement SPEC.md section 5 states for DEFINE_BUDGET_EXCEEDED: how far Brotli (quality 11) shrinks packed int6.
describe('Brotli on packed int6', () => {
  const wide = {
    name: 'brotli',
    input: { kind: 'tokens', max: 64, rows: [{ kind: 'flag', name: 'on' }] },
    net: [
      { kind: 'embed', size: 64 },
      { kind: 'biScan', size: 64 },
      { kind: 'dense', size: 64, activation: 'relu' },
    ],
    head: { kind: 'tag', labels: ['a', 'b', 'c', 'd'] },
    quant: { kind: 'int6', qatFrom: 0.7 },
  } as const satisfies CanonicalDefinition
  const modelPlan = plan(wide)
  const random = testRandom(11)
  const gauss = () => Math.sqrt(-2 * Math.log(random() + 1e-12)) * Math.cos(2 * Math.PI * random())
  const draws: Record<string, () => number> = {
    gaussian: gauss,
    laplace: () => (random() < 0.5 ? -1 : 1) * Math.log(random() + 1e-12),
    'student t, 3 degrees of freedom': () => gauss() / Math.sqrt((gauss() ** 2 + gauss() ** 2 + gauss() ** 2) / 3),
  }
  const packed = modelPlan.ops
    .flatMap((op) => op.tensors)
    .reduce((total, tensor) => total + Math.ceil((tensor.length * 6) / 8), 0)
  const ratio = (weights: Float32Array) =>
    brotliCompressSync(encode(toWeightsFile(modelPlan, weights)), {
      params: { [constants.BROTLI_PARAM_QUALITY]: 11 },
    }).length / packed

  it.each(Object.keys(draws))('shrinks %s weights to more than half their packed size', (name) => {
    const draw = draws[name] ?? gauss
    const weights = Float32Array.from({ length: modelPlan.size }, () => draw() * 0.3)
    expect(ratio(weights)).toBeGreaterThan(1 / BROTLI_BUDGET_FACTOR)
  })

  it('shrinks a table of mostly zero rows below half, which is why the byte check leaves the table out', () => {
    const big = plan({ ...wide, input: { kind: 'tokens', max: 64, rows: [{ kind: 'hash', buckets: 2048, k: 2 }] } })
    const [table] = big.ops[0]?.tensors ?? []
    const weights = Float32Array.from({ length: big.size }, () => gauss() * 0.3)
    if (table === undefined) throw new Error('no table')
    for (let row = 0; row < 2048; row++) {
      if (row % 3 !== 0) weights.fill(0, table.offset + row * 64, table.offset + (row + 1) * 64)
    }
    const bigPacked = big.ops
      .flatMap((op) => op.tensors)
      .reduce((total, tensor) => total + Math.ceil((tensor.length * 6) / 8), 0)
    const bytes = brotliCompressSync(encode(toWeightsFile(big, weights)), {
      params: { [constants.BROTLI_PARAM_QUALITY]: 11 },
    }).length
    expect(bytes / bigPacked).toBeLessThan(1 / BROTLI_BUDGET_FACTOR)
  })
})
