// Reads the binary weights format, version 1 (SPEC.md section 5, Byte layout), for `loadModel`. Every shipped model
// carries this file, so the writer and the reader that only the harness uses live in `weights.ts`,
// and nothing here imports `quant.ts`.

import { engineError, GpuEngineError } from '../load-errors.ts'
import { definitionJson, plan, planTensors } from './plan-core.ts'
import type { CanonicalDefinition, ModelPlan } from '../types.ts'

/**
 * The largest int6 scale: the largest float32 whose `float32(31 * scale)` is finite (bits `0x7d042107`). Only the
 * largest float32 as a tensor's largest magnitude rounds to a scale above it, one float32 step higher.
 */
export const MAX_INT6_SCALE = 1.0976848951050486e37

/** The format version this code writes and reads. */
export const WEIGHTS_VERSION = 1

export const MAGIC = [0x47, 0x50, 0x45, 0x57] // "GPEW"
export const HEADER_BYTES = 24
/** True on little-endian hosts, where Float32Array and Uint32Array bytes match the format's byte order. */
export const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1
/** A tensor record with an empty name and rank 0: name length and padding, the type word, scale and payload size. */
const MIN_RECORD_BYTES = 16

export function pad4(length: number): number {
  return (length + 3) & ~3
}

export function payloadBytes(bitWidth: 6 | 32, count: number): number {
  return bitWidth === 6 ? Math.ceil((count * 6) / 8) : count * 4
}

export function countOf(shape: readonly number[]): number {
  return shape.reduce((product, dim) => product * dim, 1)
}

export function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((dim, index) => dim === b[index])
}

/** Why a scale cannot be written as a float32 in the tensor record. */
export function scaleProblem(bitWidth: number, scale: number): string | undefined {
  const text = Object.is(scale, -0) ? '-0' : String(scale)
  if (!Number.isFinite(Math.fround(scale)) || scale < 0 || Object.is(scale, -0)) return `has scale ${text}`
  if (bitWidth === 32 && scale !== 1) return `is a float32 tensor with scale ${text}, expected 1`
  return undefined
}

export function invalid(message: string): GpuEngineError {
  return engineError('WEIGHTS_FORMAT_INVALID', message)
}

/** Reads bytes in order and fails with `WEIGHTS_FORMAT_INVALID` instead of reading past the end. */
class Reader {
  at = 0
  readonly view: DataView
  readonly bytes: Uint8Array

  constructor(bytes: Uint8Array) {
    this.bytes = bytes
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  }

  need(count: number, what: string): number {
    const start = this.at
    if (start + count > this.bytes.length) {
      throw invalid(`the file ends at byte ${this.bytes.length}, ${what} needs bytes ${start} to ${start + count}`)
    }
    this.at += count
    return start
  }

  u8(what: string): number {
    return this.view.getUint8(this.need(1, what))
  }

  u16(what: string): number {
    return this.view.getUint16(this.need(2, what), true)
  }

  u32(what: string): number {
    return this.view.getUint32(this.need(4, what), true)
  }

  f32(what: string): number {
    return this.view.getFloat32(this.need(4, what), true)
  }

  slice(count: number, what: string): Uint8Array {
    const start = this.need(count, what)
    return this.bytes.subarray(start, start + count)
  }

  zeros(count: number, what: string): void {
    const start = this.need(count, what)
    for (let i = start; i < start + count; i++) {
      if (this.bytes[i] !== 0) throw invalid(`${what} at byte ${start} is not zero`)
    }
  }

  padTo4(what: string): void {
    this.zeros(pad4(this.at) - this.at, what)
  }
}

const strictUtf8 = new TextDecoder('utf-8', { fatal: true })

function utf8(bytes: Uint8Array, what: string): string {
  try {
    return strictUtf8.decode(bytes)
  } catch {
    throw invalid(`${what} is not valid UTF-8`)
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** The outer shape only. `plan` checks every field inside; a definition it rejects is reported as an invalid file. */
function isDefinitionShape(value: unknown): value is CanonicalDefinition {
  return (
    isRecord(value) &&
    typeof value.name === 'string' &&
    isRecord(value.input) &&
    Array.isArray(value.net) &&
    isRecord(value.head)
  )
}

function parseDefinition(text: string): CanonicalDefinition {
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw invalid('the definition is not valid JSON')
  }
  if (!isDefinitionShape(parsed)) {
    throw invalid('the definition JSON is not an object with `name`, `input`, `net` and `head`')
  }
  if (definitionJson(parsed) !== text) throw invalid('the definition JSON is not in canonical form')
  return parsed
}

export function planOf(definition: CanonicalDefinition): ModelPlan {
  try {
    return plan(definition)
  } catch (error) {
    const reason = error instanceof GpuEngineError ? error.message : String(error)
    throw invalid(`the definition cannot be planned: ${reason}`)
  }
}

interface TensorHeader {
  readonly name: string
  readonly shape: readonly number[]
  readonly bitWidth: 6 | 32
  readonly scale: number
  readonly count: number
  readonly bytes: number
}

function readTensorRecord(reader: Reader, index: number): TensorHeader {
  const what = `tensor record ${index}`
  const name = utf8(reader.slice(reader.u16(what), what), `${what} name`)
  reader.padTo4(`${what} name padding`)
  const bitWidth = reader.u8(what)
  if (bitWidth !== 6 && bitWidth !== 32) throw invalid(`${what} has bit width ${bitWidth}, expected 6 or 32`)
  const rank = reader.u8(what)
  reader.zeros(2, `${what} reserved field`)
  const shape = Array.from({ length: rank }, () => reader.u32(what))
  const scale = reader.f32(what)
  const problem = scaleProblem(bitWidth, scale)
  if (problem !== undefined) throw invalid(`${what} ${problem}`)
  const bytes = reader.u32(what)
  const count = countOf(shape)
  const expected = payloadBytes(bitWidth, count)
  if (bytes !== expected) throw invalid(`${what} declares ${bytes} payload bytes, its shape needs ${expected}`)
  return { name, shape, bitWidth, scale, count, bytes }
}

/** The 6-bit code of value `index`. */
function codeAt(payload: Uint8Array, index: number): number {
  const bit = index * 6
  const byte = bit >> 3
  return ((payload[byte]! | ((payload[byte + 1] ?? 0) << 8)) >>> (bit & 7)) & 63
}

export function unpackPayload(
  reader: Reader,
  header: TensorHeader,
  target: Float32Array | Int8Array,
  offset: number,
  scaleValues: boolean,
): void {
  const what = `payload of '${header.name}'`
  const payload = reader.slice(header.bytes, what)
  const { count, scale } = header
  if (header.bitWidth === 32) {
    if (LITTLE_ENDIAN && (payload.byteOffset & 3) === 0) {
      const words = new Uint32Array(payload.buffer, payload.byteOffset, count)
      const floats = new Float32Array(payload.buffer, payload.byteOffset, count)
      for (let index = 0; index < count; index++) {
        if ((words[index]! & 0x7f800000) === 0x7f800000) {
          throw invalid(`${what} holds ${floats[index]} at value ${index}`)
        }
      }
      target.set(floats, offset)
    } else {
      const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength)
      for (let index = 0; index < count; index++) {
        const value = view.getFloat32(index * 4, true)
        if (!Number.isFinite(value)) throw invalid(`${what} holds ${value} at value ${index}`)
        target[offset + index] = value
      }
    }
    reader.padTo4(`${what} padding`)
    return
  }
  const full = count & ~3
  const factor = scaleValues ? scale : 1
  const checkOverflow = scaleValues && Math.fround(scale) > MAX_INT6_SCALE
  let p = 0
  for (let index = 0; index < full; index += 4) {
    const word = payload[p]! | (payload[p + 1]! << 8) | (payload[p + 2]! << 16)
    p += 3
    const c0 = word & 63
    const c1 = (word >>> 6) & 63
    const c2 = (word >>> 12) & 63
    const c3 = (word >>> 18) & 63
    if (c0 === 0 || c1 === 0 || c2 === 0 || c3 === 0) {
      const bad = c0 === 0 ? index : c1 === 0 ? index + 1 : c2 === 0 ? index + 2 : index + 3
      throw invalid(`${what} holds code 0 at value ${bad}; codes run from 1 to 63`)
    }
    target[offset + index] = (c0 - 32) * factor
    target[offset + index + 1] = (c1 - 32) * factor
    target[offset + index + 2] = (c2 - 32) * factor
    target[offset + index + 3] = (c3 - 32) * factor
  }
  for (let index = full; index < count; index++) {
    const code = codeAt(payload, index)
    if (code === 0) throw invalid(`${what} holds code 0 at value ${index}; codes run from 1 to 63`)
    target[offset + index] = (code - 32) * factor
  }
  const usedBits = count * 6
  if (usedBits % 8 !== 0 && (payload[header.bytes - 1] ?? 0) >> (usedBits % 8) !== 0) {
    throw invalid(`${what} has bits set after its last value`)
  }
  reader.padTo4(`${what} padding`)
  if (checkOverflow) {
    for (let index = 0; index < count; index++) {
      if (!Number.isFinite(target[offset + index])) {
        throw invalid(
          `${what}: level ${codeAt(payload, index) - 32} at scale ${Math.fround(scale)} dequantizes to infinity; write the file again from its float weights`,
        )
      }
    }
  }
}

export function readHeaderAndRecords(bytes: Uint8Array): {
  readonly reader: Reader
  readonly version: number
  readonly hash: string
  readonly definition: CanonicalDefinition
  readonly records: readonly TensorHeader[]
} {
  const reader = new Reader(bytes)
  const magic = reader.slice(4, 'the magic')
  if (!MAGIC.every((byte, index) => magic[index] === byte)) throw invalid('the file does not start with "GPEW"')
  const version = reader.u16('the version')
  if (version !== WEIGHTS_VERSION) {
    throw engineError(
      'WEIGHTS_VERSION_UNSUPPORTED',
      `the file has format version ${version}, this runtime reads ${WEIGHTS_VERSION}`,
    )
  }
  reader.zeros(2, 'the flags')
  const lanes = [reader.u32('the hash'), reader.u32('the hash')]
  const hash = lanes.map((lane) => lane.toString(16).padStart(8, '0')).join('')
  const jsonLength = reader.u32('the definition length')
  const tensorCount = reader.u32('the tensor count')
  const definition = parseDefinition(utf8(reader.slice(jsonLength, 'the definition'), 'the definition'))
  reader.padTo4('the definition padding')
  if (tensorCount * MIN_RECORD_BYTES > bytes.length - reader.at) {
    throw invalid(`the file declares ${tensorCount} tensors, more than its ${bytes.length} bytes can hold`)
  }
  const records = Array.from({ length: tensorCount }, (_, index) => readTensorRecord(reader, index))
  // Before any array is allocated, so a short file with a huge shape cannot ask for gigabytes.
  const declared = records.reduce((total, record) => total + pad4(record.bytes), 0)
  if (declared > bytes.length - reader.at) {
    throw invalid(`the file declares ${declared} payload bytes and has ${bytes.length - reader.at} left`)
  }
  return { reader, version, hash, definition, records }
}

function checkRecordsAgainstPlan(hash: string, records: readonly TensorHeader[], modelPlan: ModelPlan): void {
  if (hash !== modelPlan.hash) {
    throw engineError(
      'WEIGHTS_DEFINITION_MISMATCH',
      `the file hash is ${hash}, the definition hashes to ${modelPlan.hash}`,
    )
  }
  const planned = planTensors(modelPlan)
  if (records.length !== planned.length) {
    throw engineError(
      'WEIGHTS_DEFINITION_MISMATCH',
      `the file has ${records.length} tensors, the definition plans ${planned.length}`,
    )
  }
  const bitWidth = modelPlan.definition.quant === undefined ? 32 : 6
  for (let index = 0; index < planned.length; index++) {
    const expected = planned[index]!
    const tensor = records[index]
    if (tensor === undefined) continue
    if (tensor.name !== expected.name || !sameShape(tensor.shape, expected.shape) || tensor.bitWidth !== bitWidth) {
      throw engineError(
        'WEIGHTS_DEFINITION_MISMATCH',
        `tensor ${index} is '${tensor.name}' [${tensor.shape.join(', ')}] at ${tensor.bitWidth} bits, the definition plans '${expected.name}' [${expected.shape.join(', ')}] at ${bitWidth} bits`,
      )
    }
  }
}

/**
 * Reads a weights file, checks it against the plan of its definition, and dequantizes directly into one Float32Array
 * so runtime loading skips intermediate per-tensor Int8Arrays and avoids planning twice.
 */
export function decodeWithPlan(bytes: Uint8Array): {
  readonly hash: string
  readonly plan: ModelPlan
  readonly weights: Float32Array
} {
  const { reader, hash, definition, records } = readHeaderAndRecords(bytes)
  let total = 0
  for (let i = 0; i < records.length; i++) total += records[i]!.count
  const weights = new Float32Array(total)
  let offset = 0
  for (let i = 0; i < records.length; i++) {
    const record = records[i]!
    unpackPayload(reader, record, weights, offset, true)
    offset += record.count
  }
  if (reader.at !== bytes.length) throw invalid(`${bytes.length - reader.at} bytes follow the last payload`)
  const modelPlan = planOf(definition)
  checkRecordsAgainstPlan(hash, records, modelPlan)
  return { hash, plan: modelPlan, weights }
}
