import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { forward } from '../../src/kit/forward.ts'
import { plan } from '../../src/kit/plan.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { createPreviousRun, REUSE_MAX_BYTES, REUSE_MIN_MACS, runCpu, type PreviousRun } from '../../src/runtime/cpu.ts'
import { runLogits } from '../../src/runtime/logits.ts'
import type { Head, Layer, ModelDefinition, ModelInput, ModelPlan, TensorSpec } from '../../src/types.ts'
import { seededWeights } from './model.ts'

const tag: Head = { kind: 'tag', labels: ['a', 'b', 'c', 'd', 'e'] }
const pooled: Head = { kind: 'pooled', outputs: 3 }
const retrieve: Head = { kind: 'retrieve', size: 6 }
const embed = (size: number): Layer => ({ kind: 'embed', size })
const conv = (taps: number): Layer => ({ kind: 'conv', taps })
const biScan = (size: number): Layer => ({ kind: 'biScan', size })
const dense = (size: number, activation: 'relu' | 'tanh' | 'none'): Layer => ({ kind: 'dense', size, activation })

const nets: readonly (readonly [name: string, net: readonly Layer[]])[] = [
  ['embed', [embed(64)]],
  ['pointwise', [embed(32), dense(32, 'relu')]],
  ['one conv', [embed(48), conv(3)]],
  ['stacked convs of two radii', [embed(40), conv(7), dense(41, 'tanh'), conv(3)]],
  ['one scan', [embed(24), biScan(12)]],
  ['conv, scan, dense', [embed(24), conv(5), biScan(12), dense(21, 'relu')]],
  ['stacked scans with a conv between them', [embed(16), biScan(9), conv(5), dense(17, 'none'), biScan(8), conv(3)]],
]
const heads: readonly (readonly [name: string, head: Head])[] = [
  ['tag', tag],
  ['pooled', pooled],
  ['retrieve', retrieve],
]

const model = (net: readonly Layer[], head: Head, max = 256): ModelDefinition => ({
  name: 'previous-run',
  input: {
    kind: 'tokens',
    max,
    rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 64, k: 2 }, { kind: 'flag', name: 'on' }],
  },
  net,
  head,
  budgets: { brotliBytes: 1e8, macsPerToken: 1e8 },
})

const bits = (values: Float32Array): Uint32Array => new Uint32Array(values.slice().buffer)
const LETTERS = 'abcdefghijklmnopqrstuvwxyz'
/** `count` different words of one token each: letters only, since a digit starts a new token. */
const words = (count: number, first = 0): string[] =>
  Array.from({ length: count }, (_, index) =>
    [676, 26, 1].map((place) => LETTERS[Math.floor((index + first) / place) % 26]).join(''),
  )
const sizeOf = (tensor: TensorSpec): number => tensor.shape.reduce((size, side) => size * side, 1)

function previousOf(modelPlan: ModelPlan): PreviousRun {
  const previous = createPreviousRun(modelPlan)
  if (previous === undefined) throw new Error('expected a PreviousRun')
  return previous
}

/** Runs `input` against `previous` and expects the bits of a forward pass that knows no other run. */
function expectFresh(
  modelPlan: ModelPlan,
  weights: Float32Array,
  input: ModelInput,
  previous: PreviousRun,
): Float32Array {
  const rows = featurize(modelPlan.definition.input, input)
  const fresh = forward(modelPlan, weights, rows.rows, rows.count)
  const out = runCpu(modelPlan, weights, rows, undefined, previous)
  expect(bits(out.subarray(0, fresh.length))).toEqual(bits(fresh))
  return out
}

afterEach(() => {
  vi.restoreAllMocks()
})

/** Calls of `Math.tanh` while `work` runs: one per conv value, scan candidate and tanh dense value. */
async function tanhCalls(work: () => unknown): Promise<number> {
  const spy = vi.spyOn(Math, 'tanh')
  await work()
  const calls = spy.mock.calls.length
  spy.mockRestore()
  return calls
}

describe('a run that repeats most of the previous one', () => {
  const cases = nets.flatMap(([net, layers]) => heads.map(([head, spec]) => ({ net, layers, head, spec })))

  it.each(cases)(
    'gives the bits of a fresh pass through random edits: $net, $head head',
    ({ layers, spec, net, head }) => {
      const definition = model(layers, spec)
      const modelPlan = plan(definition)
      const random = createRandom(net.length * 31 + head.length)
      const below = (limit: number): number => Math.floor(random() * limit)
      const word = (): string => ['kg', 'miles', '12', '3', ',', 'é', '東京', 'Cup'][below(8)] ?? ''
      const { weights } = seededWeights(definition, 5)
      const previous = previousOf(modelPlan)
      let doc = words(150)
      let reused = 0
      for (let step = 0; step < 120; step++) {
        const at = below(doc.length + 1)
        const kind = random()
        if (kind < 0.3) doc.splice(at, 0, word())
        else if (kind < 0.5) doc.splice(at, 1 + below(3))
        else if (kind < 0.65) doc.splice(at, 1, word())
        else if (kind < 0.75) doc.push(word())
        else if (kind < 0.83) doc.splice(at, 0, ...Array.from({ length: below(60) }, word))
        else if (kind < 0.89) doc.length = at
        else if (kind < 0.92) doc = []
        else if (kind < 0.96) doc = Array.from({ length: below(300) }, word)
        // The other steps run the same text again.
        const kept = previous.outputs
        expectFresh(modelPlan, weights, doc.join(' '), previous)
        const { count } = featurize(definition.input, doc.join(' '))
        if (kept !== undefined && previous.outputs === kept && previous.count === count) reused++
      }
      expect(reused).toBeGreaterThan(20)
    },
  )

  it('compares the bits of a scan state, so -0 does not pass for 0', () => {
    const definition = model([embed(1), biScan(64)], tag)
    const modelPlan = plan(definition)
    const [table, scan, head] = modelPlan.ops.map((op) => op.tensors)
    const weights = new Float32Array(modelPlan.size)
    const fill = (tensor: TensorSpec | undefined, value: number): void => {
      if (!tensor) throw new Error('no tensor')
      weights.fill(value, tensor.offset, tensor.offset + sizeOf(tensor))
    }
    // Every token is -0 but a flagged one, which is -1. Gates are 0, so after a flagged token the forward state is -0 up
    // to the end, and without one it is 0. The tag head reads the forward states alone and keeps their sign.
    fill(table?.[0], -0)
    fill(table?.[1], -0)
    const rows = table?.[0]
    if (rows) weights[rows.offset + sizeOf(rows) - 1] = -1
    for (const direction of [0, 4]) {
      fill(scan?.[direction + 1], -1000)
      fill(scan?.[direction + 2], 1)
      fill(scan?.[direction + 3], -0)
    }
    const weight = head?.[0]
    fill(weight, 1)
    if (weight) {
      for (let label = 0; label < 5; label++) {
        weights.fill(-0, weight.offset + label * 128 + 64, weight.offset + label * 128 + 128)
      }
    }
    fill(head?.[1], -0)
    const previous = previousOf(modelPlan)
    const text = words(120).join(' ')
    const last = [60, 60, -1, 60].map((flagged) => {
      const on = Array.from({ length: 120 }, (_, index) => index === flagged)
      return expectFresh(modelPlan, weights, { text, flags: { on } }, previous)[119 * 5]
    })
    expect(last).toEqual([-0, -0, 0, -0])
  })

  it('reuses a previous run that holds NaN', () => {
    const definition = model([embed(16), biScan(32)], tag)
    const modelPlan = plan(definition)
    const { weights } = seededWeights(definition, 6)
    weights.fill(Number.NaN, 0, 16)
    const previous = previousOf(modelPlan)
    const doc = words(120)
    for (const text of [doc, doc, doc.with(60, 'x')]) expectFresh(modelPlan, weights, text.join(' '), previous)
  })

  it('recomputes the changed tokens and what they reach, not the text', async () => {
    const definition = model([embed(40), conv(5), dense(40, 'tanh'), conv(3)], tag)
    const { bytes } = seededWeights(definition, 7)
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const doc = words(200)
    const text = doc.join(' ')
    const edited = doc.with(100, 'changed').join(' ')
    const whole = await tanhCalls(() => loaded.run(text))
    expect(whole).toBe(200 * 40 * 3)
    // The second run finds the first one and keeps its outputs, the third one uses them.
    expect(await tanhCalls(() => loaded.run(text))).toBe(whole)
    // Nothing changed: only what an edit at the end would reach, 2 windows of the first conv and 3 of the second.
    expect(await tanhCalls(() => loaded.run(text))).toBe((2 + 2 + 3) * 40)
    // One token: 5 through the first conv and the dense layer, 7 through the second conv.
    expect(await tanhCalls(() => loaded.run(edited))).toBe((5 + 5 + 7) * 40)
    // Back, and one token removed from the middle: the 4 and then 6 windows that cross the gap.
    expect(await tanhCalls(() => loaded.run(text))).toBe((5 + 5 + 7) * 40)
    expect(await tanhCalls(() => loaded.run(doc.toSpliced(100, 1).join(' ')))).toBe((4 + 4 + 6) * 40)
  })

  it('shifts a clipped suffix after an insertion and stops at a changed flag', async () => {
    const definition = model([embed(32), dense(32, 'tanh')], tag, 128)
    const { bytes } = seededWeights(definition)
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const doc = words(128)
    const on = doc.map((_, i) => i % 3 === 0)
    for (const word of ['東京', 'cafe\u0301', '🙂', 'ไทย']) {
      doc.splice(20, 0, word)
      on.splice(20, 0, true)
      if (word === 'ไทย') on[50] = !on[50]
      const input = { text: doc.join(' '), flags: { on } }
      const fresh = await loadModel(bytes, { backend: 'cpu' })
      const expected = await fresh.run(input)
      const calls = await tanhCalls(async () => {
        expect(await loaded.run(input)).toEqual(expected)
      })
      if (word === '🙂') expect(calls).toBe(32)
      if (word === 'ไทย') expect(calls).toBe(31 * 32)
    }
  })

  it('stops a scan where its state is the kept one', async () => {
    const definition = model([embed(32), biScan(16)], tag)
    const { bytes } = seededWeights(definition, 8)
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const text = words(250)
    for (let run = 0; run < 2; run++) await loaded.run(text.join(' '))
    const calls = await tanhCalls(() => loaded.run(text.with(125, 'changed').join(' ')))
    expect(calls).toBeGreaterThan(0)
    expect(calls).toBeLessThan((250 * 32) / 2)
  })

  it('keeps nothing of a small run and leaves the previous run as it was', () => {
    const definition = model([embed(32), biScan(16)], tag)
    const modelPlan = plan(definition)
    const { weights } = seededWeights(definition, 9)
    const tokens = Math.ceil(REUSE_MIN_MACS / modelPlan.macsPerToken)
    const previous = previousOf(modelPlan)
    for (let run = 0; run < 3; run++) expectFresh(modelPlan, weights, words(tokens - 1).join(' '), previous)
    expect(previous).toEqual(previousOf(modelPlan))
    for (let run = 0; run < 2; run++) expectFresh(modelPlan, weights, words(tokens).join(' '), previous)
    const { outputs } = previous
    expect(outputs).toBeDefined()
    expectFresh(modelPlan, weights, 'short', previous)
    expect(previous).toMatchObject({ count: tokens })
    expect(expectFresh(modelPlan, weights, words(tokens).join(' '), previous)).toBe(outputs?.at(-1))
  })

  it('keeps feature rows only for unlike inputs, and never more than its bound', () => {
    const definition = model([embed(32), biScan(16)], tag)
    const modelPlan = plan(definition)
    const { weights } = seededWeights(definition, 10)
    const previous = previousOf(modelPlan)
    for (let run = 0; run < 4; run++) expectFresh(modelPlan, weights, words(200, run * 1000).join(' '), previous)
    expect(previous.outputs).toBeUndefined()
    expect(previous.rows).toHaveLength(256 * modelPlan.slots)

    // slots, embed, conv and tag head: one row of each per token. Rows grow on demand, so load allocates 0.
    const perToken = 4 * (modelPlan.slots + 64 + 64 + 5)
    const longest = Math.floor(REUSE_MAX_BYTES / perToken)
    for (const max of [longest - 1, longest, longest + 1, 1_000_000]) {
      const { room, rows } = previousOf(plan(model([embed(64), conv(3)], tag, max)))
      expect(room).toBe(Math.min(max, longest))
      expect(rows).toHaveLength(0)
    }
  })

  it('skips previous run when input.max cannot reach REUSE_MIN_MACS', () => {
    const tiny = plan(model([embed(8)], tag, 8))
    expect(tiny.macsPerToken * tiny.maxTokens).toBeLessThan(REUSE_MIN_MACS)
    expect(createPreviousRun(tiny)).toBeUndefined()
  })

  it.each([
    ['pooled', { kind: 'pooled', outputs: 256 } as const],
    ['retrieve', { kind: 'retrieve', size: 256 } as const],
  ])('keeps one head row for %s heads and accounts for it as fixed bytes in room', (_name, head) => {
    const definition = model([embed(32), conv(3)], head, 200_000)
    const modelPlan = plan(definition)
    const perToken = 4 * (modelPlan.slots + 32 + 32)
    const fixed = 4 * 256
    const expectedRoom = Math.min(200_000, Math.floor((REUSE_MAX_BYTES - fixed) / perToken))
    const previous = previousOf(modelPlan)
    expect(previous.room).toBe(expectedRoom)
    expect(previous.rows).toHaveLength(0)
    const { weights } = seededWeights(definition, 17)
    const text = words(300).join(' ')
    expectFresh(modelPlan, weights, text, previous)
    expectFresh(modelPlan, weights, text, previous)
    expect(previous.outputs).toBeDefined()
    expect(previous.outputs?.at(-1)).toHaveLength(256)
    expect(previous.outputs?.[0]).toHaveLength(512 * 32)
  })

  it('grows previous rows and outputs on demand while preserving kept prefix and suffix bits', () => {
    const definition = model([embed(32), conv(5), biScan(16)], tag, 4096)
    const modelPlan = plan(definition)
    const { weights } = seededWeights(definition, 18)
    const previous = previousOf(modelPlan)
    expect(previous.rows).toHaveLength(0)
    const base = words(1024)
    // Start small (64 tokens), trigger outputs allocation, then grow across 128, 256, 512, 1024 with edits and shrink.
    const first = base.slice(0, 64)
    expectFresh(modelPlan, weights, first.join(' '), previous)
    expectFresh(modelPlan, weights, first.join(' '), previous)
    expect(previous.outputs?.[0]).toHaveLength(64 * 32)
    const sequence = [
      // Append past 64 -> grows to 128
      base.slice(0, 100),
      // Insert in the middle past 128 -> grows to 256 while keeping both prefix and shifted suffix
      [...base.slice(0, 40), ...words(60, 2000), ...base.slice(40, 100)],
      // Grow past 256 -> 512
      base.slice(0, 300),
      // Edit inside 300
      base.slice(0, 300).with(150, 'changed'),
      // Append past 512 -> 1024
      base.slice(0, 600),
      // Shrink back down
      base.slice(0, 120),
      // Middle deletion
      base.slice(0, 120).toSpliced(50, 10),
    ]
    for (const doc of sequence) {
      expectFresh(modelPlan, weights, doc.join(' '), previous)
    }
    expect(previous.rows.length).toBeLessThanOrEqual(1024 * modelPlan.slots)
    expect(previous.outputs?.[0]?.length).toBeLessThanOrEqual(1024 * 32)
  })

  it('reuses a run by its own size, not by input.max', async () => {
    const definition = model([embed(40), conv(5), dense(40, 'tanh')], tag, 200_000)
    const { bytes } = seededWeights(definition, 15)
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const doc = words(200)
    for (let run = 0; run < 2; run++) await loaded.run(doc.join(' '))
    // One changed token: 5 windows of the conv, 5 tokens of the dense layer.
    expect(await tanhCalls(() => loaded.run(doc.with(100, 'x').join(' ')))).toBe((5 + 5) * 40)
  })

  it('gives fresh bits as runs grow past the bound and back, and keeps the bytes under it', () => {
    // Wide, so the bound is about 260 tokens.
    const definition = model([embed(8000), conv(3), conv(3), conv(3)], tag, 2000)
    const modelPlan = plan(definition)
    const { weights } = seededWeights(definition, 16)
    const previous = previousOf(modelPlan)
    const { room } = previous
    expect(room).toBeLessThan(300)
    const doc = words(room + 2)
    const bytesOf = (): number =>
      [previous.rows, ...(previous.outputs ?? [])].reduce((sum, { byteLength }) => sum + byteLength, 0)
    const sizes = [room - 1, room, room + 1, room + 2, room, 40, room + 1, room - 1]
    for (const [step, size] of sizes.entries()) {
      const { count } = previous
      const kept = previous.rows.slice()
      // Each text differs from the one before it, so a kept value taken for another text would show.
      const text = doc.slice(0, size).with(step * 3, 'x')
      expectFresh(modelPlan, weights, text.join(' '), previous)
      expect(previous.count).toBe(size > room ? count : size)
      if (size > room) expect(previous.rows).toEqual(kept)
      expect(bytesOf()).toBeLessThanOrEqual(REUSE_MAX_BYTES)
    }
    expect(previous.outputs).toBeDefined()
  })

  it.each([0, 1, 2])('leaves no previous run behind when the pass throws after %i runs', (runs) => {
    const definition = model([embed(48), conv(3)], tag)
    const modelPlan = plan(definition)
    const { weights } = seededWeights(definition, 11)
    const previous = previousOf(modelPlan)
    const doc = words(200)
    for (let run = 0; run < runs; run++) expectFresh(modelPlan, weights, doc.join(' '), previous)
    vi.spyOn(Math, 'tanh').mockImplementationOnce(() => {
      throw new Error('stopped')
    })
    const edited = featurize(definition.input, doc.with(9, 'x').join(' '))
    expect(() => runCpu(modelPlan, weights, edited, undefined, previous)).toThrow('stopped')
    expect(previous.count).toBe(0)
    if (runs === 0) {
      // The same input again resembles no run, so it is not a reason to keep outputs.
      runCpu(modelPlan, weights, edited, undefined, previous)
      expect(previous.outputs).toBeUndefined()
    }
    for (const text of [doc, doc.with(9, 'x'), doc]) expectFresh(modelPlan, weights, text.join(' '), previous)
  })
})

describe('run() and what it keeps', () => {
  const definition = model([embed(32), conv(3), biScan(16)], pooled)

  it('answers overlapping runs, a bad input between them and flags as a fresh model does', async () => {
    const { bytes } = seededWeights(definition, 12)
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const doc = words(180)
    const flagged = (at: number): { text: string; flags: { on: boolean[] } } => ({
      text: doc.join(' '),
      flags: { on: doc.map((_, index) => index === at) },
    })
    const inputs = [
      doc.join(' '),
      doc.join(' '),
      doc.with(90, 'x').join(' '),
      { text: 'a', flags: { on: [] } },
      doc.toSpliced(20, 2).join(' '),
      flagged(3),
      flagged(170),
      '',
      doc.join(' '),
    ]
    const together = await Promise.all(inputs.map((input) => loaded.run(input)))
    for (const [index, input] of inputs.entries()) {
      const fresh = await loadModel(bytes, { backend: 'cpu' })
      expect(together[index]).toEqual(await fresh.run(input))
    }
    expect(together[3]?.[0]?.code).toBe('RUN_INPUT_INVALID')
  })

  it('returns the same RUN_OUTPUT_NONFINITE for a repeated and an edited text', async () => {
    const unquantized: ModelDefinition = { ...model([embed(48), conv(3)], tag), name: 'previous-run-float' }
    const modelPlan = plan(unquantized)
    const { weights } = seededWeights(unquantized, 13)
    const last = modelPlan.ops.at(-1)?.tensors[0]
    if (!last) throw new Error('no weight')
    weights.fill(3e38, last.offset, last.offset + sizeOf(last))
    const bytes = encode(toWeightsFile(modelPlan, weights))
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const doc = words(200)
    for (const text of [doc, doc, doc.with(50, 'x'), doc]) {
      const fresh = await loadModel(bytes, { backend: 'cpu' })
      const result = await loaded.run(text.join(' '))
      expect(result[0]?.code).toBe('RUN_OUTPUT_NONFINITE')
      expect(result).toEqual(await fresh.run(text.join(' ')))
    }
  })

  it('makes the whole pass for runLogits, in an array of its own', async () => {
    const { bytes } = seededWeights(definition, 14)
    const loaded = await loadModel(bytes, { backend: 'cpu' })
    const text = words(200).join(' ')
    const whole = await tanhCalls(() => runLogits(loaded, text))
    for (let run = 0; run < 2; run++) await loaded.run(text)
    expect(await tanhCalls(() => runLogits(loaded, text))).toBe(whole)
    const [, first] = await runLogits(loaded, text)
    const [, second] = await runLogits(loaded, text)
    expect(first?.logits).toHaveLength(3)
    expect(first?.logits).not.toBe(second?.logits)
    expect(await tanhCalls(() => loaded.run(text))).toBeLessThan(whole / 2)
  })
})
