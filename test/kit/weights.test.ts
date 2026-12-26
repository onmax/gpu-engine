import { describe, expect, it } from 'vite-plus/test'
import { diagnostics, GpuEngineError, type DiagnosticCode } from '../../src/errors.ts'
import { plan } from '../../src/kit/plan.ts'
import { quantizeInto } from '../../src/kit/quant.ts'
import { decodeWithPlan } from '../../src/kit/weights-read.ts'
import { decode, dequantize, encode, toWeightsFile } from '../../src/kit/weights.ts'
import type { CanonicalDefinition } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'

const tagModel = {
  name: 'weights',
  input: {
    kind: 'tokens',
    max: 12,
    rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 32, k: 2 }, { kind: 'flag', name: 'é' }],
  },
  net: [
    { kind: 'embed', size: 6 },
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 4 },
    { kind: 'dense', size: 5, activation: 'tanh' },
  ],
  head: { kind: 'tag', labels: ['a', 'b', 'c'] },
  quant: { kind: 'int6', qatFrom: 0.7 },
} as const satisfies CanonicalDefinition

const floatModel = { ...tagModel, name: 'float', quant: undefined } satisfies CanonicalDefinition

function randomWeights(size: number, seed: number): Float32Array {
  const random = testRandom(seed)
  return Float32Array.from({ length: size }, () => (random() * 2 - 1) * 0.7)
}

function thrown(run: () => unknown): GpuEngineError {
  try {
    run()
  } catch (error) {
    if (error instanceof GpuEngineError) return error
    throw error
  }
  throw new Error('expected a GpuEngineError')
}

function expectCode(run: () => unknown, code: DiagnosticCode, message: RegExp): void {
  const error = thrown(run)
  expect(error.code).toBe(code)
  expect(error.diagnostic.message).toMatch(message)
  expect(error.diagnostic.fix).toBe(diagnostics[code].fix)
}

function referencePackInt6(levels: ArrayLike<number>): Uint8Array {
  const out = new Uint8Array(Math.ceil((levels.length * 6) / 8))
  for (let index = 0; index < levels.length; index++) {
    const code = levels[index]! + 32
    for (let bit = 0; bit < 6; bit++) {
      if ((code >> bit) & 1) {
        const pos = index * 6 + bit
        out[pos >> 3] = (out[pos >> 3] ?? 0) | (1 << (pos & 7))
      }
    }
  }
  return out
}

function firstPayloadOffset(bytes: Uint8Array): number {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const jsonLen = view.getUint32(16, true)
  const tensorCount = view.getUint32(20, true)
  let at = 24 + ((jsonLen + 3) & ~3)
  for (let t = 0; t < tensorCount; t++) {
    const nameLen = view.getUint16(at, true)
    at += (2 + nameLen + 3) & ~3
    const rank = view.getUint8(at + 1)
    at += 4 + rank * 4 + 8
  }
  return at
}

describe('encode and decode', () => {
  it('round-trips an int6 file byte-identically and dequantizes to the QAT weights', () => {
    const modelPlan = plan(tagModel)
    const weights = randomWeights(modelPlan.size, 1)
    const bytes = encode(toWeightsFile(modelPlan, weights))
    const file = decode(bytes)
    expect(encode(file)).toEqual(bytes)
    expect(file.hash).toBe(modelPlan.hash)
    expect(file.definition).toEqual(tagModel)
    const quantized = new Float32Array(modelPlan.size)
    quantizeInto(modelPlan, weights, quantized)
    expect(dequantize(file, plan(file.definition))).toEqual(quantized)
  })

  it('round-trips a float32 file byte-identically and keeps every weight', () => {
    const modelPlan = plan(floatModel)
    const weights = randomWeights(modelPlan.size, 2)
    const bytes = encode(toWeightsFile(modelPlan, weights))
    const file = decode(bytes)
    expect(file.tensors.every((tensor) => tensor.bitWidth === 32)).toBe(true)
    expect(encode(file)).toEqual(bytes)
    expect(dequantize(file, modelPlan)).toEqual(weights)
  })

  it('writes the same bytes for already quantized weights', () => {
    const modelPlan = plan(tagModel)
    const weights = randomWeights(modelPlan.size, 3)
    const quantized = new Float32Array(modelPlan.size)
    quantizeInto(modelPlan, weights, quantized)
    expect(encode(toWeightsFile(modelPlan, quantized))).toEqual(encode(toWeightsFile(modelPlan, weights)))
  })

  it('round-trips an all-zero tensor with scale 0', () => {
    const modelPlan = plan(tagModel)
    const bytes = encode(toWeightsFile(modelPlan, new Float32Array(modelPlan.size)))
    expect(encode(decode(bytes))).toEqual(bytes)
  })

  it('decodes a copy that does not start at the beginning of its buffer', () => {
    const modelPlan = plan(tagModel)
    const bytes = encode(toWeightsFile(modelPlan, randomWeights(modelPlan.size, 4)))
    const shifted = new Uint8Array(bytes.length + 3)
    shifted.set(bytes, 3)
    expect(encode(decode(shifted.subarray(3)))).toEqual(bytes)
  })

  it('packs int6 payloads byte-identically across all remainder lengths and all levels -31..31', () => {
    for (const count of [1, 2, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 66]) {
      const def = {
        name: `rem-${count}`,
        input: { kind: 'tokens', max: 4, rows: [{ kind: 'hash', buckets: count, k: 1 }] },
        net: [{ kind: 'embed', size: 1 }],
        head: { kind: 'tag', labels: ['a', 'b'] },
        quant: { kind: 'int6', qatFrom: 0.5 },
      } as const satisfies CanonicalDefinition
      const modelPlan = plan(def)
      const file = toWeightsFile(modelPlan, new Float32Array(modelPlan.size))
      const levels = new Int8Array(count)
      for (let i = 0; i < count; i++) levels[i] = ((i * 7 + count) % 63) - 31
      if (count >= 63) {
        for (let i = 0; i < 63; i++) levels[i] = i - 31
      }
      const scale = 0.25
      const updated = {
        ...file,
        tensors: file.tensors.map((tensor, idx) => (idx === 0 ? { ...tensor, scale, values: levels } : tensor)),
      }
      const bytes = encode(updated)

      const at = firstPayloadOffset(bytes)
      const expectedPayload = referencePackInt6(levels)
      const actualPayload = bytes.subarray(at, at + expectedPayload.length)
      expect(actualPayload).toEqual(expectedPayload)

      // Unused upper bits of the last payload byte and any 4-byte padding must be zero.
      const usedBits = count * 6
      if (usedBits % 8 !== 0) {
        expect(actualPayload[actualPayload.length - 1]! >> (usedBits % 8)).toBe(0)
      }
      const paddedLen = (expectedPayload.length + 3) & ~3
      for (let pad = expectedPayload.length; pad < paddedLen; pad++) {
        expect(bytes[at + pad]).toBe(0)
      }

      // Same bytes when backed by Float32Array holding exact integer levels.
      const asFloat = {
        ...updated,
        tensors: updated.tensors.map((tensor, idx) =>
          idx === 0 ? { ...tensor, values: Float32Array.from(levels) } : tensor,
        ),
      }
      expect(encode(asFloat)).toEqual(bytes)

      // Full round-trip through decode and decodeWithPlan.
      const decoded = decode(bytes)
      expect(decoded.tensors[0]?.values).toEqual(levels)
      expect(encode(decoded)).toEqual(bytes)
      const withPlan = decodeWithPlan(bytes)
      for (let i = 0; i < count; i++) {
        expect(withPlan.weights[i]).toBe(levels[i]! * scale)
      }
    }

    // Empty tensors (count 0) encode cleanly for both int6 and float32.
    const emptyBase = toWeightsFile(plan(tagModel), new Float32Array(plan(tagModel).size))
    const emptyInt6 = encode({
      ...emptyBase,
      tensors: [{ name: 'empty', shape: [0], bitWidth: 6, scale: 0, values: new Int8Array(0) }],
    })
    const emptyF32 = encode({
      ...emptyBase,
      tensors: [{ name: 'empty', shape: [0], bitWidth: 32, scale: 1, values: new Float32Array(0) }],
    })
    expect(emptyInt6.length).toBeGreaterThan(24)
    expect(emptyF32.length).toBeGreaterThan(24)
  })

  it('round-trips float32 tensors on aligned and unaligned buffers and non-zero value byteOffsets', () => {
    const modelPlan = plan(floatModel)
    const weights = randomWeights(modelPlan.size, 15)
    weights[0] = -0
    weights[1] = 0
    weights[2] = Math.fround(1e-40)
    weights[3] = 3.4028234663852886e38
    weights[4] = -3.4028234663852886e38
    const file = toWeightsFile(modelPlan, weights)
    const bytes = encode(file)

    // Encoding from Float32Array subarrays with non-zero byteOffset matches byte-for-byte.
    const shiftedFile = {
      ...file,
      tensors: file.tensors.map((tensor) => {
        const backing = new Float32Array(tensor.values.length + 3)
        backing.set(tensor.values, 2)
        return { ...tensor, values: backing.subarray(2, 2 + tensor.values.length) }
      }),
    }
    expect(encode(shiftedFile)).toEqual(bytes)

    const expectedBits = new Uint32Array(weights.buffer, weights.byteOffset, weights.length)
    for (const shift of [0, 1, 2, 3]) {
      const copy = new Uint8Array(bytes.length + shift)
      copy.set(bytes, shift)
      const slice = copy.subarray(shift)
      const decoded = decode(slice)
      expect(encode(decoded)).toEqual(bytes)
      const deq = dequantize(decoded, modelPlan)
      expect(new Uint32Array(deq.buffer, deq.byteOffset, deq.length)).toEqual(expectedBits)
      const withPlan = decodeWithPlan(slice)
      expect(new Uint32Array(withPlan.weights.buffer, withPlan.weights.byteOffset, withPlan.weights.length)).toEqual(
        expectedBits,
      )
    }
  })
})

/** One FNV-1a 32-bit lane as SPEC.md section 5 states it, in BigInt arithmetic so it shares nothing with src. */
function fnvLane(bytes: Uint8Array, lane: number): number {
  let h = (2166136261 + lane * 2654435769) % 2 ** 32
  for (const byte of bytes) h = Number((BigInt((h ^ byte) >>> 0) * 16777619n) % 2n ** 32n)
  return h >>> 0
}
// Written from the SPEC.md section 5 Byte layout alone: no src helper builds the JSON, the hash or the payload.
describe('a weights file built by hand from the SPEC table', () => {
  const json =
    '{"head":{"kind":"tag","labels":["a","b"]},"input":{"kind":"tokens","max":4,"rows":[{"kind":"flag","name":"on"}]},"name":"hand","net":[{"kind":"embed","size":2}],"quant":{"kind":"int6","qatFrom":0.5}}'

  const tensors: { name: string; shape: number[]; scale: number; levels: number[] }[] = [
    { name: '0.embed.table', shape: [1, 2], scale: 0.5, levels: [31, -31] },
    { name: '0.embed.bias', shape: [2], scale: 0.25, levels: [1, 0] },
    { name: '1.tag.weight', shape: [2, 2], scale: 0.125, levels: [-1, 2, 31, -30] },
    { name: '1.tag.bias', shape: [2], scale: 0, levels: [0, 0] },
  ]

  function build(): Uint8Array {
    const out: number[] = []
    const u8 = (value: number) => out.push(value & 0xff)
    const u16 = (value: number) => [0, 8].forEach((shift) => u8(value >> shift))
    const u32 = (value: number) => [0, 8, 16, 24].forEach((shift) => u8(value >>> shift))
    const f32 = (value: number) => {
      const view = new DataView(new ArrayBuffer(4))
      view.setFloat32(0, value, true)
      for (let k = 0; k < 4; k++) u8(view.getUint8(k))
    }
    const pad = () => {
      while (out.length % 4 !== 0) u8(0)
    }
    const jsonBytes = new TextEncoder().encode(json)
    out.push(0x47, 0x50, 0x45, 0x57)
    u16(1)
    u16(0)
    u32(fnvLane(jsonBytes, 0))
    u32(fnvLane(jsonBytes, 1))
    u32(jsonBytes.length)
    u32(tensors.length)
    out.push(...jsonBytes)
    pad()
    for (const tensor of tensors) {
      const name = new TextEncoder().encode(tensor.name)
      u16(name.length)
      out.push(...name)
      pad()
      u8(6)
      u8(tensor.shape.length)
      u16(0)
      tensor.shape.forEach(u32)
      f32(tensor.scale)
      u32(Math.ceil((tensor.levels.length * 6) / 8))
    }
    for (const tensor of tensors) {
      // Codes level + 32, 6 bits each, bit b of the payload is bit b mod 8 of byte floor(b / 8), code bit 0 first.
      const payload = Array.from({ length: Math.ceil((tensor.levels.length * 6) / 8) }, () => 0)
      tensor.levels.forEach((level, k) => {
        for (let bit = 0; bit < 6; bit++) {
          if (((level + 32) >> bit) & 1) {
            const at = (6 * k + bit) >> 3
            payload[at] = (payload[at] ?? 0) | (1 << ((6 * k + bit) % 8))
          }
        }
      })
      out.push(...payload)
      pad()
    }
    return Uint8Array.from(out)
  }

  it('decodes, and dequantizes to level times scale', () => {
    const bytes = build()
    const file = decode(bytes)
    expect(file.definition.name).toBe('hand')
    expect(file.tensors.map((tensor) => [tensor.name, tensor.shape, tensor.scale, [...tensor.values]])).toEqual(
      tensors.map((tensor) => [tensor.name, tensor.shape, tensor.scale, tensor.levels]),
    )
    expect([...dequantize(file, plan(file.definition))]).toEqual([
      15.5, -15.5, 0.25, 0, -0.125, 0.25, 3.875, -3.75, 0, 0,
    ])
    expect(encode(file)).toEqual(bytes)
  })

  it('has the hash lanes the SPEC formula gives', () => {
    expect(decode(build()).hash).toBe(plan(decode(build()).definition).hash)
    expect(fnvLane(new Uint8Array(0), 1)).toBe(0x1f54177e)
  })
})

describe('reader errors', () => {
  const modelPlan = plan(tagModel)
  const good = encode(toWeightsFile(modelPlan, randomWeights(modelPlan.size, 5)))
  const edited = (edit: (bytes: Uint8Array, view: DataView) => void) => () => {
    const bytes = good.slice()
    edit(bytes, new DataView(bytes.buffer))
    return decode(bytes)
  }
  const jsonLength = new DataView(good.buffer).getUint32(16, true)
  const firstRecord = 24 + ((jsonLength + 3) & ~3)

  it.each([
    ['the wrong magic', edited((bytes) => (bytes[0] = 0x48)), /does not start with "GPEW"/],
    ['an empty file', () => decode(new Uint8Array(0)), /ends at byte 0/],
    ['a cut-off file', () => decode(good.subarray(0, good.length - 4)), /payload bytes and has \d+ left/],
    ['a file cut off inside its JSON', () => decode(good.subarray(0, 30)), /ends at byte/],
    ['trailing bytes', () => decode(Uint8Array.from([...good, 0, 0, 0, 0])), /4 bytes follow the last payload/],
    ['a nonzero flag', edited((_, view) => view.setUint16(6, 1, true)), /the flags at byte 6 is not zero/],
    ['a huge tensor count', edited((_, view) => view.setUint32(20, 0xffffffff, true)), /declares 4294967295 tensors/],
    ['JSON that is not JSON', edited((bytes) => (bytes[24] = 0x78)), /not valid JSON/],
    ['invalid UTF-8', edited((bytes) => (bytes[25] = 0xff)), /not valid UTF-8/],
    [
      'a bit width of 8',
      edited((bytes, view) => (bytes[firstRecord + 4 * Math.ceil((2 + view.getUint16(firstRecord, true)) / 4)] = 8)),
      /bit width 8/,
    ],
    ['a nonzero reserved field', edited((bytes) => (bytes[firstRecord + 16 + 3] = 1)), /reserved field/],
    [
      'a payload size that does not fit the shape',
      edited((_, view) => view.setUint32(firstRecord + 16 + 4 + 8 + 4, 1, true)),
      /declares 1 payload bytes/,
    ],
    ['a negative scale', edited((_, view) => view.setFloat32(firstRecord + 16 + 4 + 8, -1, true)), /scale -1/],
    ['int6 code 0', edited((bytes) => bytes.fill(0, good.length - 4)), /code 0/],
    ['a scale of -0', edited((_, view) => view.setFloat32(firstRecord + 16 + 4 + 8, -0, true)), /scale -0/],
  ])('WEIGHTS_FORMAT_INVALID for %s', (_name, run, message) => {
    expectCode(run, 'WEIGHTS_FORMAT_INVALID', message)
  })

  it('round-trips an older file with a large scale when all stored levels decode to finite weights', () => {
    const file = toWeightsFile(modelPlan, new Float32Array(modelPlan.size))
    const first = file.tensors[0]
    if (first === undefined) throw new Error('no tensor')
    first.values.set([-1, 0, 1])
    const bytes = encode(file)
    const scale = Math.fround(3e37)
    new DataView(bytes.buffer).setFloat32(firstRecord + 16 + 4 + 8, scale, true)
    const decoded = decode(bytes)
    expect([...dequantize(decoded, modelPlan).subarray(0, 3)]).toEqual([-scale, 0, scale])
    expect(encode(decoded)).toEqual(bytes)
  })

  it('rejects a stored int6 level that dequantizes to infinity', () => {
    const weights = randomWeights(modelPlan.size, 12)
    weights[0] = 3.4028234663852886e38
    const bytes = encode(toWeightsFile(modelPlan, weights))
    const view = new DataView(bytes.buffer)
    expect(view.getUint32(firstRecord + 16 + 4 + 8, true)).toBe(0x7d042107)
    expect(() => decode(bytes)).not.toThrow()
    // The scale the writer gave this tensor before the cap: level 31 times it is infinity.
    view.setUint32(firstRecord + 16 + 4 + 8, 0x7d042108, true)
    expectCode(() => decode(bytes), 'WEIGHTS_FORMAT_INVALID', /dequantizes to infinity/)
    expectCode(() => decodeWithPlan(bytes), 'WEIGHTS_FORMAT_INVALID', /: level 31 at scale .* dequantizes to infinity/)
  })

  it.each([
    ['2', 2],
    ['0', 0],
    ['-0', -0],
    ['0.5', 0.5],
  ])('WEIGHTS_FORMAT_INVALID for a float32 tensor with scale %s, not 1', (name, scale) => {
    const floatPlan = plan(floatModel)
    const bytes = encode(toWeightsFile(floatPlan, randomWeights(floatPlan.size, 10)))
    const length = new DataView(bytes.buffer).getUint32(16, true)
    const record = 24 + ((length + 3) & ~3)
    // The first record: name '0.embed.table' (2 + 13 bytes, padded to 16), the type word, two dimensions, the scale.
    new DataView(bytes.buffer).setFloat32(record + 16 + 4 + 8, scale, true)
    expectCode(() => decode(bytes), 'WEIGHTS_FORMAT_INVALID', new RegExp(`scale ${name}\\b`))
  })

  it('WEIGHTS_FORMAT_INVALID for a short file that declares a huge shape, before it allocates the values', () => {
    const bytes = good.slice()
    const view = new DataView(bytes.buffer)
    // The first record: name '0.embed.table' (2 + 13 bytes, padded to 16), the type word, two dimensions, the scale.
    view.setUint32(firstRecord + 16 + 4, 2 ** 15, true)
    view.setUint32(firstRecord + 16 + 4 + 4, 2 ** 15, true)
    view.setUint32(firstRecord + 16 + 4 + 8 + 4, (2 ** 30 * 6) / 8, true)
    for (const read of [decode, decodeWithPlan]) {
      expectCode(() => read(bytes), 'WEIGHTS_FORMAT_INVALID', /declares 805\d{6} payload bytes and has \d+ left/)
    }
  })

  it('WEIGHTS_FORMAT_INVALID for JSON that is valid but not canonical', () => {
    const file = decode(good)
    const bytes = encode(file)
    const text = new TextDecoder().decode(bytes.subarray(24, 24 + jsonLength))
    // Same length, valid JSON, but with a space the canonical form does not have.
    const spaced = text.replace('"name":"weights"', '"name": "weight"')
    expect(spaced).not.toBe(text)
    bytes.set(new TextEncoder().encode(spaced), 24)
    expectCode(() => decode(bytes), 'WEIGHTS_FORMAT_INVALID', /not in canonical form/)
  })

  it('WEIGHTS_FORMAT_INVALID for a definition defineModel rejects', () => {
    const file = toWeightsFile(modelPlan, randomWeights(modelPlan.size, 6))
    const bytes = encode({ ...file, definition: { ...tagModel, head: { kind: 'tag', labels: ['a', 'a', 'c'] } } })
    expectCode(() => decode(bytes), 'WEIGHTS_FORMAT_INVALID', /cannot be planned: DEFINE_HEAD_LABELS/)
  })

  it.each(['../evil', 'a/b', ''])('WEIGHTS_FORMAT_INVALID for a definition named %j', (name) => {
    const file = toWeightsFile(modelPlan, randomWeights(modelPlan.size, 6))
    const bytes = encode({ ...file, definition: { ...tagModel, name } })
    expectCode(() => decode(bytes), 'WEIGHTS_FORMAT_INVALID', /cannot be planned: DEFINE_NAME_INVALID/)
  })

  it('WEIGHTS_VERSION_UNSUPPORTED for version 2', () => {
    expectCode(
      edited((_, view) => view.setUint16(4, 2, true)),
      'WEIGHTS_VERSION_UNSUPPORTED',
      /format version 2, this runtime reads 1/,
    )
  })

  it('WEIGHTS_DEFINITION_MISMATCH when the stored hash is not the hash of the stored definition', () => {
    expectCode(
      edited((bytes) => (bytes[8] = (bytes[8] ?? 0) ^ 1)),
      'WEIGHTS_DEFINITION_MISMATCH',
      /the file hash is/,
    )
  })

  it('WEIGHTS_DEFINITION_MISMATCH when the tensors do not match the plan', () => {
    const file = toWeightsFile(modelPlan, randomWeights(modelPlan.size, 7))
    const renamed = { ...file, tensors: file.tensors.map((tensor, k) => (k === 1 ? { ...tensor, name: 'x' } : tensor)) }
    expectCode(() => decode(encode(renamed)), 'WEIGHTS_DEFINITION_MISMATCH', /tensor 1 is 'x'/)
    expectCode(
      () => decode(encode({ ...file, tensors: file.tensors.slice(1) })),
      'WEIGHTS_DEFINITION_MISMATCH',
      /tensors, the definition plans/,
    )
    const float = toWeightsFile(plan(floatModel), randomWeights(plan(floatModel).size, 8))
    const mixed = { ...file, tensors: float.tensors }
    expectCode(
      () => decode(encode(mixed)),
      'WEIGHTS_DEFINITION_MISMATCH',
      /at 32 bits, the definition plans .* at 6 bits/,
    )
  })

  it('WEIGHTS_DEFINITION_MISMATCH when a file is dequantized against another definition', () => {
    const other = plan({ ...tagModel, head: { kind: 'tag', labels: ['a', 'b', 'd'] } })
    expectCode(() => dequantize(decode(good), other), 'WEIGHTS_DEFINITION_MISMATCH', /the definition hashes to/)
  })

  it.each([
    ['NaN', 0x7fc00000, 'NaN'],
    ['negative NaN', 0xffc00000, 'NaN'],
    ['signaling NaN', 0x7f800001, 'NaN'],
    ['+Infinity', 0x7f800000, 'Infinity'],
    ['-Infinity', 0xff800000, '-Infinity'],
  ])('WEIGHTS_FORMAT_INVALID for float32 %s on aligned and unaligned buffers', (_label, bits, expectedText) => {
    const floatPlan = plan(floatModel)
    const bytes = encode(toWeightsFile(floatPlan, randomWeights(floatPlan.size, 16)))
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    const payloadStart = firstPayloadOffset(bytes)
    const badIndex = 3
    view.setUint32(payloadStart + badIndex * 4, bits, true)
    const pattern = new RegExp(`holds ${expectedText} at value ${badIndex}$`)
    for (const shift of [0, 1]) {
      const copy = new Uint8Array(bytes.length + shift)
      copy.set(bytes, shift)
      const slice = copy.subarray(shift)
      expectCode(() => decode(slice), 'WEIGHTS_FORMAT_INVALID', pattern)
      expectCode(() => decodeWithPlan(slice), 'WEIGHTS_FORMAT_INVALID', pattern)
    }
  })
})

describe('writer checks', () => {
  const modelPlan = plan(tagModel)
  const file = toWeightsFile(modelPlan, randomWeights(modelPlan.size, 9))

  it('refuses values that do not fit the shape or the bit width', () => {
    const [first] = file.tensors
    if (first === undefined) throw new Error('no tensor')
    expect(() => encode({ ...file, tensors: [{ ...first, shape: [1] }] })).toThrow('values for shape')
    expect(() => encode({ ...file, tensors: [{ ...first, values: first.values.map(() => 40) }] })).toThrow('bit width')
    for (const bad of [-32, 32]) {
      const badInt8 = new Int8Array(first.values.length)
      badInt8[badInt8.length - 1] = bad
      expect(() => encode({ ...file, tensors: [{ ...first, values: badInt8 }] })).toThrow('bit width')
    }
    for (const bad of [-32, 32, 1.5, -0.5, Number.NaN, Infinity, -Infinity]) {
      const badFloat = new Float32Array(first.values.length)
      badFloat[badFloat.length - 1] = bad
      expect(() => encode({ ...file, tensors: [{ ...first, values: badFloat }] })).toThrow('bit width')
    }
    const floatFile = toWeightsFile(plan(floatModel), randomWeights(plan(floatModel).size, 17))
    const [floatFirst] = floatFile.tensors
    if (floatFirst === undefined) throw new Error('no tensor')
    for (const bits of [0x7fc00000, 0xffc00000, 0x7f800000, 0xff800000]) {
      const badValues = new Float32Array(floatFirst.values.length)
      new Uint32Array(badValues.buffer)[badValues.length - 1] = bits
      expect(() => encode({ ...floatFile, tensors: [{ ...floatFirst, values: badValues }] })).toThrow('bit width')
    }
    expect(() => encode({ ...file, hash: 'xyz' })).toThrow('16 hex characters')
    expect(() => toWeightsFile(modelPlan, new Float32Array(3))).toThrow(`expected ${modelPlan.size} weights`)
  })

  it('refuses a scale of -0, an overflowing int6 level and a float32 scale other than 1, which the reader would reject', () => {
    const [first] = file.tensors
    if (first === undefined) throw new Error('no tensor')
    expect(() => encode({ ...file, tensors: [{ ...first, scale: -0 }] })).toThrow('scale -0')
    expect(() => encode({ ...file, tensors: [{ ...first, scale: 1.0976850218701086e37 }] })).toThrow(
      'dequantizes to infinity',
    )
    const float = toWeightsFile(plan(floatModel), randomWeights(plan(floatModel).size, 11))
    const [floatFirst] = float.tensors
    if (floatFirst === undefined) throw new Error('no tensor')
    expect(() => encode({ ...float, tensors: [{ ...floatFirst, scale: 2 }] })).toThrow('expected 1')
  })
})
