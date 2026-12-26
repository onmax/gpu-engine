import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { plan } from '../../src/kit/plan.ts'
import { decode, dequantize, encode, toWeightsFile } from '../../src/kit/weights.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import { train } from '../../src/train/trainer.ts'
import type { Example, ModelDefinition, ModelInput } from '../../src/types.ts'
import { seededWeights, tagModel } from './model.ts'

const inputs: readonly ModelInput[] = [
  '',
  'kg',
  '12 kg to pounds',
  'how many feet in 3 miles, roughly?',
  Array.from({ length: 30 }, (_, index) => `w${index}`).join(' '),
  { text: '3 kg', flags: { unit: [false, true] } },
]

function amounts(count: number, offset: number): Example[] {
  return Array.from({ length: count }, (_, index) => ({ input: `${index + offset} kg`, gold: ['amount', 'unit'] }))
}

function bits(values: Float32Array): Uint8Array {
  return new Uint8Array(values.buffer, values.byteOffset, values.byteLength)
}

async function expectBitwiseEqual(
  definition: ModelDefinition,
  weights: Float32Array,
  bytes: Uint8Array,
): Promise<void> {
  const modelPlan = plan(definition)
  const decoded = dequantize(decode(bytes), modelPlan)
  expect(bits(decoded)).toEqual(bits(weights))
  const model = await loadModel(bytes, { backend: 'cpu' })
  for (const input of inputs) {
    const rows = featurize(definition.input, input)
    const trainer = forward(modelPlan, weights, rows.rows, rows.count)
    const [error, raw] = await runLogits(model, input)
    expect(error).toBeUndefined()
    expect(raw?.count).toBe(rows.count)
    expect(bits(raw?.logits ?? new Float32Array(0))).toEqual(bits(trainer))
  }
}

describe('the CPU backend', () => {
  it('gives logits bitwise equal to the trainer forward pass on the decoded int6 weights', async () => {
    const { weights, bytes } = seededWeights(tagModel, 3)
    await expectBitwiseEqual(tagModel, weights, bytes)
  })

  it('gives logits bitwise equal to the trainer forward pass on float32 weights', async () => {
    const { quant: _quant, ...unquantized } = tagModel
    const definition = { ...unquantized, name: 'runtime-float' }
    const { weights, bytes } = seededWeights(definition, 4)
    await expectBitwiseEqual(definition, weights, bytes)
  })

  it('gives logits bitwise equal to the trainer forward pass on the weights the trainer returns', async () => {
    const result = await train(
      tagModel,
      { train: amounts(24, 1), dev: amounts(8, 100) },
      {
        seeds: [1],
        epochs: 2,
        batch: 8,
        learningRate: 0.01,
        warmup: 0.1,
        budgetSeconds: 10,
      },
    )
    await expectBitwiseEqual(tagModel, result.weights, encode(toWeightsFile(result.plan, result.weights)))
  })

  it.each(['src/runtime/cpu.ts', 'src/train/trainer.ts'])(
    '%s runs the forward pass from src/kit/forward.ts and defines none of its own',
    (file) => {
      const source = readFileSync(new URL(`../../${file}`, import.meta.url), 'utf8')
      expect(source).toContain("import { forward } from '../kit/forward.ts'")
      expect(source).not.toMatch(/function forward\b/)
    },
  )
})
