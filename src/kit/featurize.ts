// The one featurizer: trainer, CPU runtime and WebGPU runtime all use these rows. Owner: K1.

import { engineError } from '../load-errors.ts'
import type { FeatureBlock, FeatureRow, FeatureRows, ModelInput, RowLayout, Token, TokensInput } from '../types.ts'
import {
  CLASS_DIGIT,
  CLASS_LETTER,
  CLASS_MARK,
  classOf,
  DETAIL_LOWER,
  DETAIL_PUNCTUATION,
  DETAIL_UPPER,
  detailOf,
} from './chars.ts'
import { fnv1aAsciiLower, fnv1aAsciiLowerRange, fnv1aBytes, fnvBasis } from './hash.ts'
import { scanTokenSpans, tokenize } from './tokenize.ts'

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

// ASCII punctuation code points (\p{P} within 0..127).
const ASCII_PUNCT = new Uint8Array(0x80)
for (const code of [33, 34, 35, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 58, 59, 63, 64, 91, 92, 93, 95, 123, 125]) {
  ASCII_PUNCT[code] = 1
}

/** UTF-16 units of the code point at `i`: 2 for a valid surrogate pair, else 1, matching `for...of`. */
function unitsAt(text: string, i: number): number {
  const code = text.charCodeAt(i)
  if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
    const low = text.charCodeAt(i + 1)
    if (low >= 0xdc00 && low <= 0xdfff) return 2
  }
  return 1
}

// Hiragana, katakana, unified ideographs and Hangul syllables. Lowercasing and NFC change none of them, alone or next to
// each other: each is its own lowercase and NFC form, and none is the second half of a composition
// (test/kit/chars.test.ts checks every code point).
const SETTLED = /^[\u3041-\u3096\u30a1-\u30fe\u4e00-\u9fff\uac00-\ud7a3]+$/

const encoder = new TextEncoder()
const layouts = new WeakMap<TokensInput, RowLayout>()
const declaredFlagsCache = new WeakMap<RowLayout, ReadonlySet<string>>()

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
  const len = text.length
  if (len === 0) return SHAPE_CLASS.other
  const firstCode = text.charCodeAt(0)
  if (firstCode < 0x80) {
    if (firstCode >= 48 && firstCode <= 57) return SHAPE_CLASS.digits
    if (!((firstCode >= 65 && firstCode <= 90) || (firstCode >= 97 && firstCode <= 122))) {
      return ASCII_PUNCT[firstCode] === 1 ? SHAPE_CLASS.punctuation : SHAPE_CLASS.other
    }
  } else {
    const first = text.codePointAt(0)!
    const kind = classOf(first)
    if (kind === CLASS_DIGIT) return SHAPE_CLASS.digits
    if (kind !== CLASS_LETTER && kind !== CLASS_MARK) {
      return detailOf(first) === DETAIL_PUNCTUATION ? SHAPE_CLASS.punctuation : SHAPE_CLASS.other
    }
  }
  let upper = 0
  let lower = 0
  let firstCasedIsUpper = false
  for (let i = 0; i < len;) {
    const code = text.charCodeAt(i)
    let cased: number
    if (code < 0x80) {
      cased = code >= 65 && code <= 90 ? 1 : code >= 97 && code <= 122 ? -1 : 0
      i++
    } else {
      const point = text.codePointAt(i)!
      const detail = detailOf(point)
      cased = detail === DETAIL_UPPER ? 1 : detail === DETAIL_LOWER ? -1 : 0
      i += point > 0xffff ? 2 : 1
    }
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
  const len = text.length
  for (let i = 0; i < len && length < 8; length++) i += unitsAt(text, i)
  if (length <= 2) return Math.max(length - 1, 0)
  if (length <= 4) return 2
  return length <= 7 ? 3 : 4
}

type Flags = Readonly<Record<string, readonly boolean[]>>

function inputError(message: string): Error {
  return engineError('RUN_INPUT_INVALID', message)
}

function readInput(value: ModelInput): { text: string; flags: Flags | undefined } {
  if (typeof value === 'string') return { text: value, flags: undefined }
  if (typeof value !== 'object' || value === null || typeof value.text !== 'string') {
    throw inputError('the input is not a string or a { text, flags } object')
  }
  const { flags } = value
  if (flags === undefined) return { text: value.text, flags: undefined }
  if (typeof flags !== 'object' || flags === null || Array.isArray(flags)) {
    throw inputError('flags is not an object of boolean lists')
  }
  return { text: value.text, flags }
}

/** The number of tokens of an input before the cut at `input.max`. Throws `RUN_INPUT_INVALID` like `featurize`. */
export function tokenCount(value: ModelInput): number {
  return tokenize(readInput(value).text).length
}

function declaredFlags(layout: RowLayout): ReadonlySet<string> {
  let declared = declaredFlagsCache.get(layout)
  if (declared === undefined) {
    const set = new Set<string>()
    for (const block of layout.blocks) {
      if (block.feature.kind === 'flag') set.add(block.feature.name)
    }
    declared = set
    declaredFlagsCache.set(layout, declared)
  }
  return declared
}

function checkFlags(flags: Flags, layout: RowLayout, tokens: number): void {
  const names = Object.getOwnPropertyNames(flags)
  if (names.length === 0) return
  const declared = declaredFlags(layout)
  for (const name of names) {
    const values = flags[name]
    if (!declared.has(name)) throw inputError(`flags has '${name}', which the definition does not declare`)
    if (
      !Array.isArray(values) ||
      values.length !== tokens ||
      values.findIndex((on) => typeof on !== 'boolean') !== -1
    ) {
      const count = Array.isArray(values) ? `${values.length} entries` : 'no list'
      throw inputError(`flag '${name}' has ${count}, expected ${tokens} booleans, one per token`)
    }
  }
}

function isAscii(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) >= 0x80) return false
  }
  return true
}

/** UTF-8 of text whose every character is settled: three bytes each. */
function encodeSettled(text: string): Uint8Array {
  const bytes = new Uint8Array(text.length * 3)
  for (let i = 0; i < text.length; i++) {
    const unit = text.charCodeAt(i)
    bytes[i * 3] = 0xe0 | (unit >> 12)
    bytes[i * 3 + 1] = 0x80 | ((unit >> 6) & 0x3f)
    bytes[i * 3 + 2] = 0x80 | (unit & 0x3f)
  }
  return bytes
}

/** The key a token is hashed by: lowercased, then NFC, then UTF-8. */
export function keyBytes(text: string): Uint8Array {
  // The first test spares the scripts below U+3041 the regex.
  if (text.charCodeAt(0) >= 0x3041 && SETTLED.test(text)) return encodeSettled(text)
  return encoder.encode(text.toLowerCase().normalize('NFC'))
}

function writeHashRows(
  rows: Int32Array,
  at: number,
  block: FeatureBlock,
  text: string,
  key: Uint8Array | undefined,
  buckets: number,
): void {
  const base = block.row
  for (let j = 0; j < block.slots; j++) {
    const basis = fnvBasis(j)
    let row = (key === undefined ? fnv1aAsciiLower(text, basis) : fnv1aBytes(key, basis)) % buckets
    for (;;) {
      const candidate = base + row
      let taken = false
      for (let prev = 0; prev < j; prev++) {
        if (rows[at + prev] === candidate) {
          taken = true
          break
        }
      }
      if (!taken) {
        rows[at + j] = candidate
        break
      }
      row = (row + 1) % buckets
    }
  }
}

function writeToken(
  rows: Int32Array,
  at: number,
  layout: RowLayout,
  token: Token,
  flags: Flags | undefined,
  t: number,
): void {
  let key: Uint8Array | null | undefined
  const { blocks } = layout
  for (let b = 0; b < blocks.length; b++) {
    const block = blocks[b]!
    const slot = at + block.slot
    const { feature } = block
    if (feature.kind === 'shape') {
      rows[slot] = block.row + shapeClass(token.text)
      rows[slot + 1] = block.row + SHAPE_CLASSES + lengthBucket(token.text)
    } else if (feature.kind === 'hash') {
      if (key === undefined) {
        key = isAscii(token.text) ? null : keyBytes(token.text)
      }
      writeHashRows(rows, slot, block, token.text, key ?? undefined, feature.buckets)
    } else if (flags !== undefined && Object.hasOwn(flags, feature.name) && flags[feature.name]?.[t] === true) {
      rows[slot] = block.row
    }
  }
}

function shapeClassAsciiRange(text: string, start: number, end: number): number {
  if (start >= end) return SHAPE_CLASS.other
  const firstCode = text.charCodeAt(start)
  if (firstCode >= 48 && firstCode <= 57) return SHAPE_CLASS.digits
  if (!((firstCode >= 65 && firstCode <= 90) || (firstCode >= 97 && firstCode <= 122))) {
    return ASCII_PUNCT[firstCode] === 1 ? SHAPE_CLASS.punctuation : SHAPE_CLASS.other
  }
  let upper = 0
  let lower = 0
  let firstCasedIsUpper = false
  for (let i = start; i < end; i++) {
    const code = text.charCodeAt(i)
    const cased = code >= 65 && code <= 90 ? 1 : code >= 97 && code <= 122 ? -1 : 0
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

function lengthBucketCount(length: number): number {
  if (length <= 2) return Math.max(length - 1, 0)
  if (length <= 4) return 2
  return length <= 7 ? 3 : 4
}

function writeHashRowsAsciiRange(
  rows: Int32Array,
  at: number,
  block: FeatureBlock,
  text: string,
  start: number,
  end: number,
  buckets: number,
): void {
  const base = block.row
  for (let j = 0; j < block.slots; j++) {
    let row = fnv1aAsciiLowerRange(text, start, end, fnvBasis(j)) % buckets
    for (;;) {
      const candidate = base + row
      let taken = false
      for (let prev = 0; prev < j; prev++) {
        if (rows[at + prev] === candidate) {
          taken = true
          break
        }
      }
      if (!taken) {
        rows[at + j] = candidate
        break
      }
      row = (row + 1) % buckets
    }
  }
}

function writeTokenSpan(
  rows: Int32Array,
  at: number,
  layout: RowLayout,
  text: string,
  start: number,
  end: number,
  ascii: boolean,
  flags: Flags | undefined,
  t: number,
): void {
  if (!ascii) {
    const slice = text.slice(start, end)
    writeToken(rows, at, layout, { text: slice, start, end }, flags, t)
    return
  }
  const { blocks } = layout
  for (let b = 0; b < blocks.length; b++) {
    const block = blocks[b]!
    const slot = at + block.slot
    const { feature } = block
    if (feature.kind === 'shape') {
      rows[slot] = block.row + shapeClassAsciiRange(text, start, end)
      rows[slot + 1] = block.row + SHAPE_CLASSES + lengthBucketCount(end - start)
    } else if (feature.kind === 'hash') {
      writeHashRowsAsciiRange(rows, slot, block, text, start, end, feature.buckets)
    } else if (flags !== undefined && Object.hasOwn(flags, feature.name) && flags[feature.name]?.[t] === true) {
      rows[slot] = block.row
    }
  }
}

/** Feature rows for at most `input.max` tokens, `-1` in empty slots. Reuses `buffer` when provided and large enough. */
export function featurize(input: TokensInput, value: ModelInput, buffer?: Int32Array): FeatureRows {
  const layout = rowLayout(input)
  let text: string
  let flags: Flags | undefined
  if (typeof value === 'string') {
    text = value
  } else {
    ;({ text, flags } = readInput(value))
  }
  const { slots } = layout
  const { max } = input
  // A token takes at least one UTF-16 unit, so a buffer this large holds every row and one pass can write them.
  if (flags === undefined && buffer !== undefined && buffer.length >= Math.min(max, text.length) * slots) {
    let at = 0
    const count = scanTokenSpans(text, max, (start, end, ascii) => {
      buffer.fill(-1, at, at + slots)
      writeTokenSpan(buffer, at, layout, text, start, end, ascii, undefined, 0)
      at += slots
    })
    return { count, slots, rows: buffer }
  }
  // Flag lists cover every token, so flags need the full count. Only the first `max` spans are kept either way.
  const starts: number[] = []
  const ends: number[] = []
  const asciis: boolean[] = []
  const total = scanTokenSpans(text, flags === undefined ? max : Infinity, (start, end, ascii) => {
    if (starts.length === max) return
    starts.push(start)
    ends.push(end)
    asciis.push(ascii)
  })
  if (flags !== undefined) checkFlags(flags, layout, total)
  const count = starts.length
  const needed = count * slots
  const rows =
    buffer !== undefined && buffer.length >= needed ? buffer.fill(-1, 0, needed) : new Int32Array(needed).fill(-1)
  for (let t = 0; t < count; t++) {
    writeTokenSpan(rows, t * slots, layout, text, starts[t]!, ends[t]!, asciis[t]!, flags, t)
  }
  return { count, slots, rows }
}
