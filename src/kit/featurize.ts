// The one featurizer: trainer, CPU runtime and WebGPU runtime all use these rows. Owner: K1.

import { engineError } from '../runtime-errors.ts'
import type { FeatureBlock, FeatureRow, FeatureRows, ModelInput, RowLayout, Token, TokensInput } from '../types.ts'
import { fnv1aBytes, fnvBasis } from './hash.ts'
import { tokenize } from './tokenize.ts'

/** Character class rows of a shape block, in SPEC.md section 5 order. */
export const SHAPE_CLASS = {
  lower: 0,
  upper: 1,
  title: 2,
  mixed: 3,
  caseless: 4,
  digits: 5,
  punctuation: 6,
  other: 7,
} as const
const SHAPE_CLASSES = 8
const LENGTH_BUCKETS = 5

const LETTER_OR_MARK = /^[\p{L}\p{M}]$/u
const DIGIT = /^\p{Nd}$/u
const PUNCTUATION = /^\p{P}$/u
const UPPER = /^[\p{Lu}\p{Lt}]$/u
const LOWER = /^\p{Ll}$/u

/** 1 for an uppercase letter, -1 for a lowercase one, 0 for anything else. */
function caseOf(char: string): number {
  if (UPPER.test(char)) return 1
  return LOWER.test(char) ? -1 : 0
}
// The case of each ASCII code point, read from the same patterns, so the common case skips the regex.
const ASCII_CASE = Int8Array.from({ length: 0x80 }, (_, code) => caseOf(String.fromCharCode(code)))

/** UTF-16 units of the code point at `i`: 2 above U+FFFF, else 1, the step `for...of` takes. */
function unitsAt(text: string, i: number): number {
  return (text.codePointAt(i) ?? 0) > 0xffff ? 2 : 1
}

const encoder = new TextEncoder()
const layouts = new WeakMap<TokensInput, RowLayout>()

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0
}

function featureError(message: string): Error {
  return engineError('DEFINE_FEATURE_ROW', message)
}

function blockSize(feature: FeatureRow, index: number): { rows: number; slots: number } {
  const kind: string = feature.kind
  switch (feature.kind) {
    case 'shape':
      return { rows: SHAPE_CLASSES + LENGTH_BUCKETS, slots: 2 }
    case 'hash': {
      if (!isPositiveInteger(feature.buckets)) throw featureError(`rows[${index}].buckets is not a positive integer`)
      if (!Number.isInteger(feature.k) || feature.k < 1 || feature.k > feature.buckets) {
        throw featureError(`rows[${index}].k is ${feature.k}, expected an integer from 1 to ${feature.buckets}`)
      }
      return { rows: feature.buckets, slots: feature.k }
    }
    case 'flag':
      if (typeof feature.name !== 'string' || feature.name === '')
        throw featureError(`rows[${index}] has an empty flag name`)
      return { rows: 1, slots: 1 }
    default:
      throw featureError(`rows[${index}] has the unknown kind '${kind}'`)
  }
}

function buildLayout(input: TokensInput): RowLayout {
  const kind: unknown = typeof input === 'object' && input !== null ? input.kind : undefined
  if (kind !== 'tokens') throw featureError(`input.kind is '${String(kind)}', expected 'tokens'`)
  if (!Array.isArray(input.rows)) throw featureError('rows is not an array')
  if (!isPositiveInteger(input.max)) throw featureError(`max is ${String(input.max)}, expected a positive integer`)
  if (input.rows.length === 0) throw featureError('rows is empty')
  const flags = new Set<string>()
  let shapes = 0
  let row = 0
  let slot = 0
  const blocks = input.rows.map((feature, index): FeatureBlock => {
    const size = blockSize(feature, index)
    if (feature.kind === 'shape' && ++shapes > 1) throw featureError('rows has more than one shape row')
    if (feature.kind === 'flag') {
      if (flags.has(feature.name)) throw featureError(`rows has the flag '${feature.name}' twice`)
      flags.add(feature.name)
    }
    const block = { feature, row, rows: size.rows, slot, slots: size.slots }
    row += size.rows
    slot += size.slots
    return block
  })
  return { slots: slot, rows: row, blocks }
}

/** The slots and embedding rows each feature row owns. */
export function rowLayout(input: TokensInput): RowLayout {
  let layout = layouts.get(input)
  if (layout === undefined) {
    layout = buildLayout(input)
    layouts.set(input, layout)
  }
  return layout
}

/** Character class of a token, the shape block's slot 0. */
export function shapeClass(text: string): number {
  const first = text.slice(0, unitsAt(text, 0))
  if (DIGIT.test(first)) return SHAPE_CLASS.digits
  if (!LETTER_OR_MARK.test(first)) return PUNCTUATION.test(first) ? SHAPE_CLASS.punctuation : SHAPE_CLASS.other
  let upper = 0
  let lower = 0
  let firstCasedIsUpper = false
  for (let i = 0; i < text.length;) {
    const code = text.charCodeAt(i)
    const units = code < 0x80 ? 1 : unitsAt(text, i)
    const cased = code < 0x80 ? (ASCII_CASE[code] ?? 0) : caseOf(text.slice(i, i + units))
    i += units
    if (cased === 0) continue
    if (upper === 0 && lower === 0) firstCasedIsUpper = cased > 0
    if (cased > 0) upper++
    else lower++
  }
  if (upper === 0 && lower === 0) return SHAPE_CLASS.caseless
  if (upper === 0) return SHAPE_CLASS.lower
  if (lower === 0) return SHAPE_CLASS.upper
  return firstCasedIsUpper && upper === 1 ? SHAPE_CLASS.title : SHAPE_CLASS.mixed
}

/** Length bucket of a token by code points, the shape block's slot 1. */
export function lengthBucket(text: string): number {
  // Counting stops at 8 code points, where the last bucket starts.
  let length = 0
  for (let i = 0; i < text.length && length < 8; length++) i += unitsAt(text, i)
  if (length <= 2) return Math.max(length - 1, 0)
  if (length <= 4) return 2
  return length <= 7 ? 3 : 4
}

type Flags = Readonly<Record<string, readonly boolean[]>>

function inputError(message: string): Error {
  return engineError('RUN_INPUT_INVALID', message)
}

function readInput(value: ModelInput): { text: string; flags: Flags } {
  if (typeof value === 'string') return { text: value, flags: {} }
  if (typeof value !== 'object' || value === null || typeof value.text !== 'string') {
    throw inputError('the input is not a string or a { text, flags } object')
  }
  const { flags } = value
  if (flags === undefined) return { text: value.text, flags: {} }
  if (typeof flags !== 'object' || flags === null || Array.isArray(flags)) {
    throw inputError('flags is not an object of boolean lists')
  }
  return { text: value.text, flags }
}

/** The number of tokens of an input before the cut at `input.max`. Throws `RUN_INPUT_INVALID` like `featurize`. */
export function tokenCount(value: ModelInput): number {
  return tokenize(readInput(value).text).length
}

function checkFlags(flags: Flags, layout: RowLayout, tokens: number): void {
  const declared = new Set(layout.blocks.flatMap(({ feature }) => (feature.kind === 'flag' ? [feature.name] : [])))
  for (const [name, values] of Object.entries(flags)) {
    if (!declared.has(name)) throw inputError(`flags has '${name}', which the definition does not declare`)
    if (!Array.isArray(values) || values.length !== tokens || values.some((on) => typeof on !== 'boolean')) {
      const entries = Array.isArray(values) ? `${values.length} entries` : 'no list'
      throw inputError(`flag '${name}' has ${entries}, expected ${tokens} booleans, one per token`)
    }
  }
}

function writeHashRows(rows: Int32Array, at: number, block: FeatureBlock, key: Uint8Array, buckets: number): void {
  for (let j = 0; j < block.slots; j++) {
    let row = fnv1aBytes(key, fnvBasis(j)) % buckets
    while (rows.subarray(at, at + j).includes(block.row + row)) row = (row + 1) % buckets
    rows[at + j] = block.row + row
  }
}

function writeToken(rows: Int32Array, at: number, layout: RowLayout, token: Token, flags: Flags, t: number): void {
  let key: Uint8Array | undefined
  for (const block of layout.blocks) {
    const slot = at + block.slot
    const { feature } = block
    if (feature.kind === 'shape') {
      rows[slot] = block.row + shapeClass(token.text)
      rows[slot + 1] = block.row + SHAPE_CLASSES + lengthBucket(token.text)
    } else if (feature.kind === 'hash') {
      key ??= encoder.encode(token.text.toLowerCase().normalize('NFC'))
      writeHashRows(rows, slot, block, key, feature.buckets)
    } else if (Object.hasOwn(flags, feature.name) && flags[feature.name]?.[t] === true) {
      rows[slot] = block.row
    }
  }
}

/** Feature rows for at most `input.max` tokens, `-1` in empty slots. */
export function featurize(input: TokensInput, value: ModelInput): FeatureRows {
  const layout = rowLayout(input)
  const { text, flags } = readInput(value)
  const tokens = tokenize(text)
  checkFlags(flags, layout, tokens.length)
  const count = Math.min(tokens.length, input.max)
  const { slots } = layout
  const rows = new Int32Array(count * slots).fill(-1)
  for (const [t, token] of tokens.slice(0, count).entries()) writeToken(rows, t * slots, layout, token, flags, t)
  return { count, slots, rows }
}
