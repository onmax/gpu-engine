// The binary weights format, version 1 (SPEC.md section 5, Byte layout). Owner: K2.
// The reader is strict: anything `encode` would not write is `WEIGHTS_FORMAT_INVALID`, so `encode(decode(bytes))` is
// byte-identical for every file `decode` accepts. `loadModel` reads a file through `weights-read.ts`, which every
// shipped model carries; what only the harness uses is here.

import { engineError } from '../load-errors.ts'
import { INT6_LEVELS, int6Level, int6Scale, MAX_INT6_SCALE } from './quant.ts'
import { definitionJson, planTensors } from './plan.ts'
import {
  countOf,
  HEADER_BYTES,
  invalid,
  LITTLE_ENDIAN,
  MAGIC,
  pad4,
  payloadBytes,
  planOf,
  readHeaderAndRecords,
  sameShape,
  scaleProblem,
  unpackPayload,
  WEIGHTS_VERSION,
} from './weights-read.ts'
import type { EncodedTensor, ModelPlan, WeightsFile } from '../types.ts'

const encoder = new TextEncoder()

/** Quantizes a weights array into the tensors of a weights file: int6 when the definition has `quant`, else float32. */
export function toWeightsFile(modelPlan: ModelPlan, weights: Float32Array): WeightsFile {
  if (weights.length !== modelPlan.size) {
    throw new RangeError(`expected ${modelPlan.size} weights, got ${weights.length}`)
  }
  const int6 = modelPlan.definition.quant !== undefined
  const tensors = planTensors(modelPlan).map(({ name, shape, offset, length }): EncodedTensor => {
    if (!int6) return { name, shape, bitWidth: 32, scale: 1, values: weights.slice(offset, offset + length) }
    const scale = int6Scale(weights, offset, length)
    const values = new Int8Array(length)
    for (let index = 0; index < length; index++) values[index] = int6Level(weights[offset + index] ?? 0, scale)
    return { name, shape, bitWidth: 6, scale, values }
  })
  return { version: WEIGHTS_VERSION, hash: modelPlan.hash, definition: modelPlan.definition, tensors }
}

function checkAgainstPlan(file: WeightsFile, modelPlan: ModelPlan): void {
  if (file.hash !== modelPlan.hash) {
    throw engineError(
      'WEIGHTS_DEFINITION_MISMATCH',
      `the file hash is ${file.hash}, the definition hashes to ${modelPlan.hash}`,
    )
  }
  const planned = planTensors(modelPlan)
  if (file.tensors.length !== planned.length) {
    throw engineError(
      'WEIGHTS_DEFINITION_MISMATCH',
      `the file has ${file.tensors.length} tensors, the definition plans ${planned.length}`,
    )
  }
  const bitWidth = modelPlan.definition.quant === undefined ? 32 : 6
  for (const [index, expected] of planned.entries()) {
    const tensor = file.tensors[index]
    if (tensor === undefined) continue
    if (tensor.name !== expected.name || !sameShape(tensor.shape, expected.shape) || tensor.bitWidth !== bitWidth) {
      throw engineError(
        'WEIGHTS_DEFINITION_MISMATCH',
        `tensor ${index} is '${tensor.name}' [${tensor.shape.join(', ')}] at ${tensor.bitWidth} bits, the definition plans '${expected.name}' [${expected.shape.join(', ')}] at ${bitWidth} bits`,
      )
    }
  }
}

function writeWeights(file: WeightsFile, modelPlan: ModelPlan): Float32Array {
  const weights = new Float32Array(modelPlan.size)
  const planned = planTensors(modelPlan)
  for (let index = 0; index < planned.length; index++) {
    const tensor = file.tensors[index]
    if (tensor === undefined) continue
    const { offset } = planned[index]!
    if (tensor.bitWidth === 32) {
      weights.set(tensor.values, offset)
    } else {
      const { values, scale } = tensor
      for (let at = 0; at < values.length; at++) weights[offset + at] = values[at]! * scale
    }
  }
  return weights
}

/** The float32 weights array the forward pass reads. Throws `WEIGHTS_DEFINITION_MISMATCH` when the file does not fit the plan. */
export function dequantize(file: WeightsFile, modelPlan: ModelPlan): Float32Array {
  checkAgainstPlan(file, modelPlan)
  return writeWeights(file, modelPlan)
}

function overflowingLevel(tensor: EncodedTensor): string | undefined {
  const scale = Math.fround(tensor.scale)
  if (tensor.bitWidth !== 6 || scale <= MAX_INT6_SCALE) return undefined
  const { values } = tensor
  for (let index = 0; index < values.length; index++) {
    const level = values[index]!
    if (!Number.isFinite(Math.fround(level * scale))) {
      return `level ${level} at scale ${scale} dequantizes to infinity; write the file again from its float weights`
    }
  }
  return undefined
}

function valuesFit(tensor: EncodedTensor): boolean {
  const { values } = tensor
  if (tensor.bitWidth === 6) {
    if (values instanceof Int8Array) {
      for (let index = 0; index < values.length; index++) {
        const value = values[index]!
        if (value < -INT6_LEVELS || value > INT6_LEVELS) return false
      }
      return true
    }
    for (let index = 0; index < values.length; index++) {
      const value = values[index]!
      if (!Number.isInteger(value) || value < -INT6_LEVELS || value > INT6_LEVELS) return false
    }
    return true
  }
  if (values instanceof Float32Array) {
    const words = new Uint32Array(values.buffer, values.byteOffset, values.length)
    for (let index = 0; index < words.length; index++) {
      if ((words[index]! & 0x7f800000) === 0x7f800000) return false
    }
    return true
  }
  for (let index = 0; index < values.length; index++) {
    if (!Number.isFinite(values[index]!)) return false
  }
  return true
}

function checkTensor(tensor: EncodedTensor): void {
  if (tensor.values.length !== countOf(tensor.shape)) {
    throw new RangeError(
      `tensor '${tensor.name}' has ${tensor.values.length} values for shape [${tensor.shape.join(', ')}]`,
    )
  }
  const problem = scaleProblem(tensor.bitWidth, tensor.scale) ?? overflowingLevel(tensor)
  if (problem !== undefined) throw new RangeError(`tensor '${tensor.name}' ${problem}`)
  if (!valuesFit(tensor)) {
    throw new RangeError(`tensor '${tensor.name}' holds a value its bit width cannot store`)
  }
}

function packInt6(values: Int8Array | Float32Array, out: Uint8Array, at: number): void {
  const count = values.length
  const full = count & ~3
  let p = at
  for (let index = 0; index < full; index += 4) {
    const c0 = values[index]! + 32
    const c1 = values[index + 1]! + 32
    const c2 = values[index + 2]! + 32
    const c3 = values[index + 3]! + 32
    out[p] = c0 | ((c1 & 3) << 6)
    out[p + 1] = (c1 >> 2) | ((c2 & 15) << 4)
    out[p + 2] = (c2 >> 4) | (c3 << 2)
    p += 3
  }
  const rem = count - full
  if (rem >= 1) {
    const c0 = values[full]! + 32
    if (rem === 1) {
      out[p] = c0
    } else {
      const c1 = values[full + 1]! + 32
      out[p] = c0 | ((c1 & 3) << 6)
      if (rem === 2) {
        out[p + 1] = c1 >> 2
      } else {
        const c2 = values[full + 2]! + 32
        out[p + 1] = (c1 >> 2) | ((c2 & 15) << 4)
        out[p + 2] = c2 >> 4
      }
    }
  }
}

/** Writes a weights file. `encode(decode(bytes))` is byte-identical. */
export function encode(file: WeightsFile): Uint8Array {
  if (!/^[0-9a-f]{16}$/.test(file.hash)) throw new RangeError(`hash '${file.hash}' is not 16 hex characters`)
  const json = encoder.encode(definitionJson(file.definition))
  const names = file.tensors.map((tensor) => encoder.encode(tensor.name))
  let length = HEADER_BYTES + pad4(json.length)
  for (const [index, tensor] of file.tensors.entries()) {
    checkTensor(tensor)
    length += pad4(2 + (names[index]?.length ?? 0)) + 4 + 4 * tensor.shape.length + 8
  }
  for (const tensor of file.tensors) length += pad4(payloadBytes(tensor.bitWidth, tensor.values.length))

  const bytes = new Uint8Array(length)
  const view = new DataView(bytes.buffer)
  bytes.set(MAGIC, 0)
  view.setUint16(4, file.version, true)
  view.setUint16(6, 0, true)
  view.setUint32(8, Number.parseInt(file.hash.slice(0, 8), 16), true)
  view.setUint32(12, Number.parseInt(file.hash.slice(8), 16), true)
  view.setUint32(16, json.length, true)
  view.setUint32(20, file.tensors.length, true)
  bytes.set(json, HEADER_BYTES)
  let at = HEADER_BYTES + pad4(json.length)
  for (const [index, tensor] of file.tensors.entries()) {
    const name = names[index] ?? new Uint8Array(0)
    view.setUint16(at, name.length, true)
    bytes.set(name, at + 2)
    at += pad4(2 + name.length)
    view.setUint8(at, tensor.bitWidth)
    view.setUint8(at + 1, tensor.shape.length)
    view.setUint16(at + 2, 0, true)
    at += 4
    for (const dim of tensor.shape) {
      view.setUint32(at, dim, true)
      at += 4
    }
    view.setFloat32(at, tensor.scale, true)
    view.setUint32(at + 4, payloadBytes(tensor.bitWidth, tensor.values.length), true)
    at += 8
  }
  for (const tensor of file.tensors) {
    const { values } = tensor
    if (tensor.bitWidth === 32) {
      if (LITTLE_ENDIAN && values instanceof Float32Array) {
        bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), at)
      } else {
        for (let index = 0; index < values.length; index++) view.setFloat32(at + 4 * index, values[index]!, true)
      }
    } else {
      packInt6(values, bytes, at)
    }
    at += pad4(payloadBytes(tensor.bitWidth, values.length))
  }
  return bytes
}

/**
 * Reads a weights file and checks it against the plan of the definition it carries.
 * Throws `WEIGHTS_FORMAT_INVALID`, `WEIGHTS_VERSION_UNSUPPORTED` or `WEIGHTS_DEFINITION_MISMATCH`.
 */
export function decode(bytes: Uint8Array): WeightsFile {
  const { reader, version, hash, definition, records } = readHeaderAndRecords(bytes)
  const tensors: EncodedTensor[] = records.map((record) => {
    const values = record.bitWidth === 32 ? new Float32Array(record.count) : new Int8Array(record.count)
    unpackPayload(reader, record, values, 0, false)
    const decoded: EncodedTensor = {
      name: record.name,
      shape: record.shape,
      bitWidth: record.bitWidth,
      scale: record.scale,
      values,
    }
    const problem = overflowingLevel(decoded)
    if (problem !== undefined) throw invalid(`payload of '${record.name}': ${problem}`)
    return decoded
  })
  if (reader.at !== bytes.length) throw invalid(`${bytes.length - reader.at} bytes follow the last payload`)
  const file: WeightsFile = { version, hash, definition, tensors }
  checkAgainstPlan(file, planOf(definition))
  return file
}
