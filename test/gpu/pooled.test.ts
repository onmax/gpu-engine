import { create } from 'webgpu'
import { describe, expect, it } from 'vite-plus/test'
import { defineModel } from '../../src/define.ts'
import { pool, pooled, pooledTensors } from '../../src/heads/pooled.ts'
import { LONG } from '../../src/kit/long.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { loadModel, runLogits } from '../../src/runtime/load.ts'
import type { ModelDefinition, PooledClassHead, PooledValuesHead } from '../../src/types.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
// The entry point a Node host passes as `gpu`. Kept referenced: Dawn crashes when its instance is collected.
const dawn = create([])
const F32_MAX = 3.4028234663852886e38
const maxTokens = 48
const classHead: PooledClassHead = { kind: 'pooled', labels: ['question', 'request', 'statement', 'other'] }
const valuesHead: PooledValuesHead = { kind: 'pooled', outputs: 3 }

/** The largest absolute difference between the first `length` values of two arrays. */
function maxDifference(a: Float32Array, b: Float32Array, length: number): number {
  let largest = 0
  for (let k = 0; k < length; k++) largest = Math.max(largest, Math.abs((a[k] ?? 0) - (b[k] ?? 0)))
  return largest
}

describe.skipIf(!rig)(`pooled WGSL on ${rig?.adapter ?? 'no adapter'}`, () => {
  // The rig reads back `n * outWidth` floats; a pooled head writes its `outWidth` logits first.
  describe.each([
    ['class', classHead],
    ['values', valuesHead],
  ] as const)('%s head', (_form, head) => {
    it.each([1, 2, maxTokens])('n = %i equals the CPU logits within 1e-5 and decodes the same', async (n) => {
      const inWidth = 20
      const random = testRandom(n * 17 + inWidth)
      const { op, size } = planOp(head, inWidth, { offset: 5 })
      const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
      const input = Float32Array.from({ length: maxTokens * inWidth }, () => random() * 2 - 1)
      const cpu = pooled.forward(op, w, input, n)
      const gpu = (await rig!.run(pooled, op, w, input, n, maxTokens)).subarray(0, op.outWidth)
      expect(maxDifference(gpu, cpu, op.outWidth)).toBeLessThanOrEqual(1e-5)
      const decoded = pooled.decode(head, gpu, n)
      if (typeof decoded === 'string') expect(decoded).toBe(pooled.decode(head, cpu, n))
      else expect(maxDifference(Float32Array.from(decoded), cpu, op.outWidth)).toBeLessThanOrEqual(1e-5)
    })
  })

  it('a one-token model, whose buffers cannot hold the pooled vector, runs one linear pass and equals the CPU', async () => {
    const inWidth = 6
    const random = testRandom(5)
    const { op, size } = planOp(classHead, inWidth)
    expect(pooled.wgsl(op, { maxTokens: 1, maxWidth: inWidth }).map((pass) => pass.label)).toEqual([
      'pooled 0 one token',
    ])
    const w = Float32Array.from({ length: size }, () => random() * 2 - 1)
    const input = Float32Array.from({ length: inWidth }, () => random() * 2 - 1)
    const cpu = pooled.forward(op, w, input, 1)
    const gpu = await rig!.run(pooled, op, w, input, 1, 1)
    expect(maxDifference(gpu, cpu, op.outWidth)).toBeLessThanOrEqual(1e-5)
  })
})

// The pool on finite values near the float32 limit (SPEC.md section 5, `pooled` head). One channel per case, read back
// through an identity linear step, so the output is the pooled vector itself: [mean, max].
const extremes: readonly (readonly [string, readonly number[]])[] = [
  ['the largest float32, once', [F32_MAX]],
  ['the largest float32, twice', [F32_MAX, F32_MAX]],
  ['the largest float32, 3 times', [F32_MAX, F32_MAX, F32_MAX]],
  ['the largest float32, 48 times', Array(48).fill(F32_MAX)],
  ['its negative, 5 times', Array(5).fill(-F32_MAX)],
  ['its negative, 48 times', Array(48).fill(-F32_MAX)],
  ['1e38, 7 times', Array(7).fill(1e38)],
  ['-1e38, 4 times', Array(4).fill(-1e38)],
  ['1e35, 47 times (above 2^120 / n)', Array(47).fill(1e35)],
  ['2^118, 4 times (at 2^120 / n)', Array(4).fill(2 ** 118)],
  ['max, -max, max', [F32_MAX, -F32_MAX, F32_MAX]],
  ['max, max, -max, -max, max', [F32_MAX, F32_MAX, -F32_MAX, -F32_MAX, F32_MAX]],
  ['-max, then 1e38 four times', [-F32_MAX, 1e38, 1e38, 1e38, 1e38]],
  ['max, 1.5, -max', [F32_MAX, 1.5, -F32_MAX]],
  ['max, then small values', [F32_MAX, 1, -2, 3e-30, 0, 7]],
  ['3e38 and its negative, 9 values', [3e38, -3e38, 3e38, -3e38, 3e38, -3e38, 3e38, -3e38, 3e38]],
  ['small values only', [1e-30, -3e-30, 2.5e-30]],
]

describe.skipIf(!rig).each([maxTokens, LONG])(
  `the pooled WGSL pool on finite values near the float32 limit, input.max %i, ${rig?.adapter ?? 'no adapter'}`,
  (inputMax) => {
    it.each([1, -1])('keeps the residual after opposite extrema cancel (sign %i)', async (sign) => {
      const { op, size } = planOp({ kind: 'pooled', outputs: 1 }, 1, { offset: 3 })
      const weights = new Float32Array(size)
      weights[pooledTensors(op).weight] = 1
      const input = Float32Array.of(sign * F32_MAX, -sign * F32_MAX, sign * 1.5)
      const logits = await rig!.run(
        pooled,
        op,
        weights,
        input,
        input.length,
        Math.max(input.length, inputMax === LONG ? LONG : 0),
      )
      // WGSL division may be off by 2.5 ulp; a lost residual gives 0.
      expect(Math.abs((logits[0] ?? 0) - sign * 0.5)).toBeLessThanOrEqual(2 ** -22)
    })

    it('keeps a mean finite when the values that overflow are in different parts of the run', async () => {
      const { op, size } = planOp({ kind: 'pooled', outputs: 1 }, 1, { offset: 3 })
      const weights = new Float32Array(size)
      weights[pooledTensors(op).weight] = 1
      const input = new Float32Array(inputMax).fill(F32_MAX)
      expect((await rig!.run(pooled, op, weights, input, inputMax, inputMax))[0]).toBe(F32_MAX)
      input.fill(-F32_MAX, inputMax / 2)
      const [mean] = await rig!.run(pooled, op, weights, input, inputMax, inputMax)
      // The bound of the cases below. The true mean is 0.
      expect(Math.abs(mean ?? NaN)).toBeLessThanOrEqual((inputMax + 2) * 2 ** -21 * F32_MAX)
    })

    it.each(extremes)(
      '%s: a finite mean between min and max, within the stated error of the CPU',
      async (_name, values) => {
        const n = values.length
        const head: PooledValuesHead = { kind: 'pooled', outputs: 2 }
        const { op, size } = planOp(head, 1, { offset: 3 })
        const { weight } = pooledTensors(op)
        const w = new Float32Array(size)
        w[weight] = 1
        w[weight + 3] = 1
        const input = new Float32Array(inputMax)
        input.set(values)
        const x = input.subarray(0, n)
        const cpu = pool(x, n, 1).pooled
        const [mean, max] = (await rig!.run(pooled, op, w, input, n, inputMax)).subarray(0, 2)
        const least = Math.min(...x)
        const top = Math.max(...x)
        expect(max).toBe(top)
        expect(Number.isFinite(mean)).toBe(true)
        expect(mean).toBeGreaterThanOrEqual(least)
        expect(mean).toBeLessThanOrEqual(top)
        // A few float32 ulps of the largest magnitude per token.
        const largest = Math.max(Math.abs(least), Math.abs(top))
        expect(Math.abs((mean ?? 0) - (cpu[0] ?? 0))).toBeLessThanOrEqual((n + 2) * 2 ** -21 * largest)
        if (least === top && largest > 2 ** 120 / n) expect(mean).toBe(top)
      },
    )
  },
)

// The same values through the public entry point: one token value per run, every token the embed bias.
function extremeModel(head: ModelDefinition['head']): ModelDefinition {
  return defineModel({
    name: 'pool-limit',
    input: { kind: 'tokens', rows: [{ kind: 'shape' }], max: 8 },
    net: [{ kind: 'embed', size: 1 }],
    head,
    budgets: { brotliBytes: 8000, macsPerToken: 500 },
  })
}

const counts = [0, 1, 2, 3, 4, 5, 8, 11]

/** `count` tokens of the same word. */
function words(count: number): string {
  return Array(count).fill('x').join(' ')
}

function extremeWeights(definition: ModelDefinition, value: number, meanWeight: number): Uint8Array {
  const modelPlan = plan(definition)
  const values = new Float32Array(modelPlan.size)
  const [embed, head] = modelPlan.ops
  values[embed?.tensors[1]?.offset ?? -1] = value
  values[head?.tensors[0]?.offset ?? -1] = meanWeight
  return encode(toWeightsFile(modelPlan, values))
}

describe.skipIf(!rig)(`loadModel on CPU and ${rig?.adapter ?? 'no adapter'} with tokens near the float32 limit`, () => {
  it.each([1, 1e38, -1e38, F32_MAX, -F32_MAX])(
    'a pooled values model whose tokens all hold %d gives the CPU value',
    async (value) => {
      const bytes = extremeWeights(extremeModel({ kind: 'pooled', outputs: 1 }), value, 1)
      const cpu = await loadModel(bytes, { backend: 'cpu' })
      const webgpu = await loadModel(bytes, { backend: 'webgpu', gpu: dawn })
      try {
        expect(webgpu.inspect().backend).toBe('webgpu')
        for (const count of counts) {
          const expected = count === 0 ? 0 : Math.fround(value)
          expect(await cpu.run(words(count))).toEqual([undefined, [expected]])
          expect(await webgpu.run(words(count))).toEqual([undefined, [expected]])
        }
      } finally {
        await Promise.all([cpu.destroy(), webgpu.destroy()])
      }
    },
  )

  it.each([F32_MAX, -F32_MAX])(
    'a retrieve model whose tokens all hold %d scores the rows as the CPU does',
    async (value) => {
      const table = [
        { id: 'one', text: 'x' },
        { id: 'three', text: 'x x x' },
      ]
      const bytes = extremeWeights(extremeModel({ kind: 'retrieve', size: 1 }), value, 1e-30)
      const cpu = await loadModel(bytes, { backend: 'cpu', table })
      const webgpu = await loadModel(bytes, { backend: 'webgpu', gpu: dawn, table })
      try {
        for (const count of counts.slice(1)) {
          const [cpuError, cpuRaw] = await runLogits(cpu, words(count))
          const [gpuError, gpuRaw] = await runLogits(webgpu, words(count))
          expect([cpuError, gpuError]).toEqual([undefined, undefined])
          expect(gpuRaw?.logits).toEqual(cpuRaw?.logits)
          expect(Number.isFinite(gpuRaw?.logits[0])).toBe(true)
        }
      } finally {
        await Promise.all([cpu.destroy(), webgpu.destroy()])
      }
    },
  )
})
