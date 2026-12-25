// Row vectors shared between live retrieve models with the same definition and weights (SPEC.md section 9, Rows shared
// between models). Holds only weak references, so a table lives as long as a model that uses it. Browser-safe.

import { definitionJson } from '../kit/plan.ts'
import type { ModelPlan, TableRow } from '../types.ts'
import { driveJob, encodeRows, encodeTableInSlices, type EncodedTable, type SlicedJob } from './table.ts'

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
/** The running encodes. Only the loads that drive one hold it, so an abandoned one is finished by a later load or lost. */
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

/** The row of `held` with the text of row `index` of `texts`, at that position from the start or from the end, or -1. */
function alignedRow(held: readonly string[], texts: readonly string[], index: number): number {
  if (index < held.length && held[index] === texts[index]) return index
  const fromEnd = index + held.length - texts.length
  return fromEnd >= 0 && held[fromEnd] === texts[index] ? fromEnd : -1
}

/** How many of the rows sampled from `texts` have an aligned row in `held`. */
function agreement(held: readonly string[], texts: readonly string[]): number {
  const samples = Math.min(SAMPLES, texts.length)
  let agree = 0
  for (let k = 0; k < samples; k++) {
    if (alignedRow(held, texts, Math.floor((k * texts.length) / samples)) !== -1) agree++
  }
  return agree
}

/** The live rows of the same encoder that agree with `texts` on the most sampled rows, the newest on a tie. */
function closestRows(modelPlan: ModelPlan, weights: Float32Array, texts: readonly string[]): SharedRows | undefined {
  let closest: SharedRows | undefined
  let most = -1
  for (const ref of live.slice(-MAX_TABLES)) {
    const rows = ref.deref()
    // Rows taken from other rows share their weights array, so equal weights are compared once.
    if (rows === undefined || !(rows.weights === closest?.weights || sameEncoder(rows, modelPlan, weights))) continue
    const agree = agreement(rows.texts, texts)
    if (agree < most) continue
    closest = rows
    most = agree
  }
  return closest
}

/** For each of `texts`, a row of `held` with the same text, or -1. */
function findRows(held: readonly string[], texts: readonly string[]): Int32Array {
  const found = new Int32Array(texts.length)
  const missing: string[] = []
  for (const [index, text] of texts.entries()) {
    found[index] = alignedRow(held, texts, index)
    if (found[index] === -1) missing.push(text)
  }
  if (missing.length === 0 || held.length > missing.length * LOOKUP_FACTOR) return found
  // An unrelated table holds none of a few missing texts, and then the map is not worth building.
  const step = Math.ceil(missing.length / SAMPLES)
  const sample = new Set(missing.filter((_, index) => index % step === 0))
  if (!held.some((text) => sample.has(text))) return found
  const rowOf = new Map<string, number>()
  for (const [row, text] of held.entries()) rowOf.set(text, row)
  for (const [index, text] of texts.entries()) if (found[index] === -1) found[index] = rowOf.get(text) ?? -1
  return found
}

/**
 * The row vectors of `table`: those of `from` for the texts it holds, the others encoded.
 * @yields At the pauses of `encodeRows`.
 */
function* takeRows(
  from: SharedRows,
  found: Int32Array,
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
): Generator<undefined, Float32Array, undefined> {
  const missing = table.filter((_, index) => found[index] === -1)
  if (missing.length === table.length) return (yield* encodeRows(modelPlan, weights, table)).vectors
  const size = modelPlan.outWidth
  const vectors = new Float32Array(table.length * size)
  const encoded = missing.length === 0 ? from.vectors : (yield* encodeRows(modelPlan, weights, missing)).vectors
  let next = 0
  for (let start = 0; start < table.length;) {
    const taken = found[start] !== -1
    const row = taken ? (found[start] ?? 0) : next
    // One copy per run of rows that follow each other in the source.
    let end = start + 1
    while (end < table.length && found[end] === (taken ? row + end - start : -1)) end++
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
 * to encode, which no model may hold yet.
 * @yields At the pauses of `encodeRows`.
 */
function* rowsFor(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
  texts: readonly string[],
  finished: SharedRows | undefined,
): Generator<undefined, SharedRows, undefined> {
  const from = closestRows(modelPlan, weights, texts) ?? finished
  let rows: SharedRows
  if (from === undefined) {
    rows = { plan: modelPlan, weights, texts, vectors: (yield* encodeRows(modelPlan, weights, table)).vectors }
  } else {
    const found = findRows(from.texts, texts)
    if (from.texts.length === texts.length && found.every((row, index) => row === index)) {
      // The newest again, so tables loaded since do not push a table still in use out of reach.
      rows = from
      live = live.filter((ref) => ref.deref() !== from)
    } else {
      rows = { ...from, texts, vectors: yield* takeRows(from, found, modelPlan, from.weights, table) }
    }
  }
  live.push(new WeakRef(rows))
  return rows
}

/** A running encode of the same encoder that holds enough of `texts`, in few enough rows, to be worth driving. */
function overlappingEncode(
  modelPlan: ModelPlan,
  weights: Float32Array,
  texts: readonly string[],
): Encoding | undefined {
  encodings = encodings.filter((ref) => {
    const encoding = ref.deref()
    return encoding !== undefined && encoding.outcome === undefined
  })
  const enough = Math.min(SAMPLES, texts.length) / 2
  for (const ref of encodings) {
    const other = ref.deref()
    if (other === undefined || other.texts.length > texts.length * LOOKUP_FACTOR) continue
    if (agreement(other.texts, texts) >= enough && sameEncoder(other, modelPlan, weights)) return other
  }
  return undefined
}

/**
 * The encoded table of a checked `table`, bitwise what `encodeTable` returns, and the shared rows behind it. The model
 * uses `rows.weights`, the same bits as `weights`, and keeps `rows` referenced for as long as later loads may take
 * from it.
 */
export async function shareTable(
  modelPlan: ModelPlan,
  weights: Float32Array,
  table: readonly TableRow[],
): Promise<{ readonly table: EncodedTable; readonly rows: SharedRows }> {
  live = live.filter((ref) => ref.deref() !== undefined)
  const texts = table.map((row) => row.text)
  const encodedWith = (rows: SharedRows) => ({
    table: { ids: table.map((row) => row.id), rows: table.length, size: modelPlan.outWidth, vectors: rows.vectors },
    rows,
  })
  if (weights.length > table.length * MAX_WEIGHTS_PER_ROW) {
    const { vectors } = await encodeTableInSlices(modelPlan, weights, table)
    return encodedWith({ plan: modelPlan, weights, texts, vectors })
  }
  // Looks again after each encode: of the loads that drove one, the first may have started another. Nothing yields
  // between the last look and the push, so two loads never both start.
  let finished: SharedRows | undefined
  let other = overlappingEncode(modelPlan, weights, texts)
  while (other !== undefined) {
    try {
      finished = await driveJob(other)
    } catch {
      // The load that started it reports the error. This one encodes its own rows.
    }
    other = overlappingEncode(modelPlan, weights, texts)
  }
  const steps = rowsFor(modelPlan, weights, table, texts, finished)
  const encoding: Encoding = { plan: modelPlan, weights, texts, steps, slices: 0 }
  encodings.push(new WeakRef(encoding))
  return encodedWith(await driveJob(encoding))
}
