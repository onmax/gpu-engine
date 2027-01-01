// Row vectors shared between live retrieve models with the same definition and weights (SPEC.md section 9, Rows shared
// between models). Holds only weak references, so a table lives as long as a model that uses it. Browser-safe.

import { definitionJson } from '../kit/plan-core.ts'
import type { ModelPlan } from '../types.ts'
import { driveJob, encodeVectors, sampleIndex, type CheckedTable, type EncodedTable, type SlicedJob } from './table.ts'

/** A table's texts and what encodes them. */
interface EncoderTexts {
  readonly plan: ModelPlan
  readonly weights: Float32Array
  readonly texts: readonly string[]
}

/** The row vectors of one table and all they depend on. Models share it, so nothing writes to it once it is built. */
export interface SharedRows extends EncoderTexts {
  readonly vectors: Float32Array
}

/** The encode of a table, driven by every load that wants its rows. */
interface Encoding extends EncoderTexts, SlicedJob<SharedRows> {}

/** Rows sampled of a new table to find the live table closest to it, and to tell whether looking up texts can pay. */
const SAMPLES = 16
/** Texts are looked up in a live table of at most this many times the missing rows. */
const LOOKUP_FACTOR = 2
/** Live tables compared with a new one, the newest. */
const MAX_TABLES = 64
/**
 * Weights per row from which a load shares nothing. Comparing 1000 weights takes about 1 us, and encoding a row takes
 * a small tower 1 to 4 us, so a small table is encoded sooner than a large file is compared.
 */
const MAX_WEIGHTS_PER_ROW = 1000

/** The shared rows of live models, the latest used by a load last. A load adds them once every row is encoded. */
let live: WeakRef<SharedRows>[] = []
/** The running encodes, and ended ones not collected yet. Only the loads that drive one hold it, so an abandoned one is finished by a later load or lost. */
let encodings: WeakRef<Encoding>[] = []

function sameBits(a: Float32Array, b: Float32Array): boolean {
  if (a === b) return true
  if (a.length !== b.length) return false
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length)
  const y = new Uint32Array(b.buffer, b.byteOffset, b.length)
  // From the end: models trained from one base differ in the head, whose weights come last.
  for (let i = x.length - 1; i >= 0; i--) if (x[i] !== y[i]) return false
  return true
}

/** Whether both encode every text to the same bits. The hash is only the cheap first test. */
function sameEncoder(rows: EncoderTexts, modelPlan: ModelPlan, weights: Float32Array): boolean {
  return (
    rows.plan.hash === modelPlan.hash &&
    definitionJson(rows.plan.definition) === definitionJson(modelPlan.definition) &&
    sameBits(rows.weights, weights)
  )
}

/** Moving one row shifts its neighbors by one and puts it at the other end of the changed range. */
function matchMove(held: readonly string[], texts: readonly string[], found: Int32Array): void {
  const first = found.indexOf(-1)
  const last = found.lastIndexOf(-1)
  for (let i = first; i <= last; i++) {
    if (found[i] !== -1) continue
    const text = texts[i]
    if (text === held[i + 1]) found[i] = i + 1
    else if (text === held[i - 1]) found[i] = i - 1
    else if (text === held[first]) found[i] = first
    else if (text === held[last]) found[i] = last
  }
}

/** The row of `held` with the text of row `index` of `texts`, at that position from the start or from the end, or -1. */
function alignedRow(held: readonly string[], texts: readonly string[], index: number): number {
  if (index < held.length && held[index] === texts[index]) return index
  const fromEnd = index + held.length - texts.length
  return fromEnd >= 0 && held[fromEnd] === texts[index] ? fromEnd : -1
}

/** How many of the rows sampled from `texts` have an aligned row in `held`. */
function agreement(held: readonly string[], texts: readonly string[]): number {
  const len = texts.length
  const samples = Math.min(SAMPLES, len)
  let agree = 0
  for (let k = 0; k < samples; k++) {
    if (alignedRow(held, texts, sampleIndex(k, samples, len)) !== -1) agree++
  }
  return agree
}

function sameTexts(a: readonly string[], b: readonly string[]): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}

/** The live rows of the same encoder that agree with `texts` on the most sampled rows, preferring an exact match, else the newest on a tie. */
function closestRows(modelPlan: ModelPlan, weights: Float32Array, texts: readonly string[]): SharedRows | undefined {
  let closest: SharedRows | undefined
  let most = -1
  const samples = Math.min(SAMPLES, texts.length)
  for (let i = live.length - 1; i >= Math.max(0, live.length - MAX_TABLES); i--) {
    const rows = live[i]!.deref()
    // Rows taken from other rows share their weights array, so equal weights are compared once.
    if (rows === undefined || !(rows.weights === closest?.weights || sameEncoder(rows, modelPlan, weights))) continue
    const agree = agreement(rows.texts, texts)
    if (agree === samples && sameTexts(rows.texts, texts)) return rows
    if (agree <= most) continue
    closest = rows
    most = agree
  }
  return closest
}

/** For each of `texts`, a row of `held` with the same text, or -1. `undefined` when every text matches in order. */
function findRows(held: readonly string[], texts: readonly string[]): Int32Array | undefined {
  if (sameTexts(held, texts)) return undefined
  const found = new Int32Array(texts.length)
  const missing: number[] = []
  for (let index = 0; index < texts.length; index++) {
    const at = alignedRow(held, texts, index)
    found[index] = at
    if (at === -1) missing.push(index)
  }
  if (missing.length === 0) return found
  if (held.length > missing.length * LOOKUP_FACTOR) {
    if (held.length === texts.length) matchMove(held, texts, found)
    return found
  }
  // An unrelated table holds none of a few missing texts, and then the map is not worth building.
  const samples = Math.min(SAMPLES, missing.length)
  const sample = new Set<string>()
  for (let j = 0; j < samples; j++) sample.add(texts[missing[sampleIndex(j, samples, missing.length)]!]!)
  if (!held.some((text) => sample.has(text))) return found
  const rowOf = new Map<string, number>()
  for (let row = 0; row < held.length; row++) rowOf.set(held[row]!, row)
  for (const index of missing) found[index] = rowOf.get(texts[index]!) ?? -1
  return found
}

/**
 * The row vectors of `texts`: those of `from` for the texts it holds, the others encoded.
 * @yields At the pauses of `encodeVectors`.
 */
function* takeRows(
  from: SharedRows,
  found: Int32Array,
  modelPlan: ModelPlan,
  weights: Float32Array,
  texts: readonly string[],
): Generator<undefined, Float32Array, undefined> {
  const len = texts.length
  const missing: string[] = []
  for (let i = 0; i < len; i++) {
    if (found[i] === -1) missing.push(texts[i]!)
  }
  if (missing.length === len) return yield* encodeVectors(modelPlan, weights, texts)
  const size = modelPlan.outWidth
  const vectors = new Float32Array(len * size)
  const encoded = missing.length === 0 ? from.vectors : yield* encodeVectors(modelPlan, weights, missing)
  let next = 0
  for (let start = 0; start < len;) {
    const taken = found[start] !== -1
    const row = taken ? (found[start] ?? 0) : next
    // One copy per run of rows that follow each other in the source.
    let end = start + 1
    while (end < len && found[end] === (taken ? row + end - start : -1)) end++
    if (!taken) next += end - start
    const source = taken ? from.vectors : encoded
    vectors.set(source.subarray(row * size, (row + end - start) * size), start * size)
    start = end
  }
  return vectors
}

/**
 * The shared rows of `texts`: live ones when every text is equal, else new ones that take what a live table holds. The
 * last step makes the rows live, so nobody finds rows that are not complete. `finished` are rows this load just helped
 * to encode, which no model may hold yet. Rows that are not `worthwhile` are neither looked up nor made live.
 * @yields At the pauses of `encodeVectors`.
 */
function* rowsFor(
  modelPlan: ModelPlan,
  weights: Float32Array,
  texts: readonly string[],
  worthwhile: boolean,
  finished: SharedRows | undefined,
): Generator<undefined, SharedRows, undefined> {
  const from = worthwhile ? (closestRows(modelPlan, weights, texts) ?? finished) : undefined
  let rows: SharedRows
  if (from === undefined) {
    rows = { plan: modelPlan, weights, texts, vectors: yield* encodeVectors(modelPlan, weights, texts) }
  } else {
    const found = findRows(from.texts, texts)
    if (found === undefined) {
      // The newest again, so tables loaded since do not push a table still in use out of reach.
      rows = from
      live = live.filter((ref) => ref.deref() !== from)
    } else {
      rows = { ...from, texts, vectors: yield* takeRows(from, found, modelPlan, from.weights, texts) }
    }
  }
  if (worthwhile) live.push(new WeakRef(rows))
  return rows
}

/** A running encode of the same encoder that holds enough of `texts`, in few enough rows, to be worth driving. */
function overlappingEncode(
  modelPlan: ModelPlan,
  weights: Float32Array,
  texts: readonly string[],
): Encoding | undefined {
  const enough = Math.min(SAMPLES, texts.length) / 2
  return encodings
    .map((ref) => ref.deref())
    .find(
      (other) =>
        other !== undefined &&
        other.outcome === undefined &&
        other.texts.length <= texts.length * LOOKUP_FACTOR &&
        agreement(other.texts, texts) >= enough &&
        sameEncoder(other, modelPlan, weights),
    )
}

const isAlive = (ref: WeakRef<object>) => ref.deref() !== undefined

/**
 * The encoded table of a checked `table`, bitwise what `encodeTable` returns, and the shared rows behind it. The model
 * uses `rows.weights`, the same bits as `weights`, and keeps `rows` referenced while they are `findable`, for as long
 * as later loads may take from them.
 */
export async function shareTable(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: CheckedTable,
): Promise<{ readonly table: EncodedTable; readonly rows: SharedRows; readonly findable: boolean }> {
  live = live.filter(isAlive)
  encodings = encodings.filter(isAlive)
  const { ids, texts } = table
  const worthwhile = weights.length <= texts.length * MAX_WEIGHTS_PER_ROW
  // Looks again after each encode: of the loads that drove one, the first may have started another. Nothing yields
  // between the last look and the push, so two loads never both start.
  let finished: SharedRows | undefined
  let other = worthwhile ? overlappingEncode(modelPlan, weights, texts) : undefined
  while (other !== undefined) {
    try {
      finished = await driveJob(other)
    } catch {
      // The load that started it reports the error. This one encodes its own rows.
    }
    other = overlappingEncode(modelPlan, weights, texts)
  }
  const steps = rowsFor(modelPlan, weights, texts, worthwhile, finished)
  const encoding: Encoding = { plan: modelPlan, weights, texts, steps, slices: 0 }
  if (worthwhile) encodings.push(new WeakRef(encoding))
  const rows = await driveJob(encoding)
  return {
    table: { ids, rows: ids.length, size: modelPlan.outWidth, vectors: rows.vectors },
    rows,
    findable: worthwhile,
  }
}
