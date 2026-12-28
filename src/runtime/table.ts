// A retrieve head's table, checked and encoded once through the shared tower. Owner: RH1.
// `loadModel` and the harness's scoring both encode with this, on the one forward pass, so the row vectors the
// runtime scores against are bitwise those the harness scored on dev. Browser-safe.

import { engineError } from '../load-errors.ts'
import { featurize } from '../kit/featurize.ts'
import { createForwardScratch, forward } from '../kit/forward.ts'
import type { ModelPlan } from '../types.ts'

/** The table's ids in table order and their row vectors, `vectors[r * size + i]`. */
export interface EncodedTable {
  readonly ids: readonly string[]
  readonly rows: number
  readonly size: number
  readonly vectors: Float32Array
}

/** A checked table's ids and texts in table order. */
export interface CheckedTable {
  readonly ids: readonly string[]
  readonly texts: readonly string[]
}

/** Stratified quasi-random index in `[0, len)` for sample `j` of `samples`, avoiding phase-locking on periodic edits. */
export function sampleIndex(j: number, samples: number, len: number): number {
  return Math.floor((j + ((j * 2654435761) >>> 0) / 4294967296) * (len / samples))
}

function isRowObject(value: unknown): value is { readonly id?: unknown; readonly text?: unknown } {
  return typeof value === 'object' && value !== null
}

/**
 * The table's checked ids and texts, or `RUN_TABLE_MISSING` when there are none or a row is not `{ id, text }` with a
 * non-empty string `id` that no earlier row used and a string `text`. Names the row by position, never its text.
 */
export function checkTable(table: unknown): CheckedTable {
  if (!Array.isArray(table) || table.length === 0) {
    throw engineError('RUN_TABLE_MISSING', 'a retrieve model needs `table`, a non-empty array of { id, text } rows')
  }
  const seen = new Set<string>()
  const ids: string[] = []
  const texts: string[] = []
  for (let index = 0; index < table.length; index++) {
    const row: unknown = table[index]
    const id = isRowObject(row) ? row.id : undefined
    const text = isRowObject(row) ? row.text : undefined
    if (typeof id !== 'string' || id === '' || typeof text !== 'string') {
      throw engineError('RUN_TABLE_MISSING', `table[${index}] is not a { id, text } row with a non-empty string id`)
    }
    seen.add(id)
    if (seen.size !== index + 1) {
      throw engineError('RUN_TABLE_MISSING', `table[${index}] repeats the id of an earlier row`)
    }
    ids.push(id)
    texts.push(text)
  }
  return { ids, texts }
}

/**
 * UTF-16 units of text between two pauses, about 8 rows of a few words: reading the clock at each such row costs a
 * browser 6% of the encode.
 */
const PAUSE_UNITS = 256
/** Minimum row count for running the duplicate-text probe before building a dedup map. */
const DEDUP_PROBE_MIN = 64
/** Maximum stratified samples inspected by the duplicate-text probe. */
const DEDUP_PROBE_MAX = 2048

/**
 * Encodes every text with the one forward pass: its text featurized, then the tower to `size` values. Pauses after
 * every `PAUSE_UNITS` of text, so one loop serves the synchronous and the sliced encode. Reuses already-encoded row
 * vectors for duplicate texts without changing any vector bit. Nothing a pause can change is read after it.
 */
export function* encodeVectors(
  modelPlan: ModelPlan,
  weights: Float32Array,
  texts: readonly string[],
): Generator<undefined, Float32Array, undefined> {
  const len = texts.length
  const size = modelPlan.outWidth
  const vectors = new Float32Array(len * size)
  // Every row reuses one rows buffer and one scratch. A text has at most one token per UTF-16 unit, so short tables
  // stay cheap under a large `input.max`.
  let maxTokens = 0
  for (let i = 0; i < len && maxTokens < modelPlan.maxTokens; i++) {
    maxTokens = Math.max(maxTokens, Math.min(texts[i]!.length, modelPlan.maxTokens))
  }
  const buffer = new Int32Array(maxTokens * modelPlan.slots)
  const scratch = createForwardScratch(modelPlan, maxTokens)
  let seen: Map<string, number> | undefined
  if (len >= DEDUP_PROBE_MIN) {
    const samples = Math.min(DEDUP_PROBE_MAX, len)
    const probe = new Set<string>()
    for (let j = 0; j < samples; j++) {
      probe.add(texts[sampleIndex(j, samples, len)]!)
      if (probe.size !== j + 1) {
        seen = new Map()
        break
      }
    }
  }
  let prevText: string | undefined
  let units = 0
  for (let index = 0; index < len; index++) {
    if (units >= PAUSE_UNITS) {
      units = 0
      yield
    }
    const text = texts[index]!
    units += text.length + 1
    const dest = index * size
    const first = text === prevText ? index - 1 : seen?.get(text)
    prevText = text
    if (first !== undefined) {
      vectors.copyWithin(dest, first * size, (first + 1) * size)
      continue
    }
    seen?.set(text, index)
    const { rows, count } = featurize(modelPlan.definition.input, text, buffer)
    const out = forward(modelPlan, weights, rows, count, undefined, undefined, scratch)
    // `out` is a scratch buffer the next row overwrites, and longer than one vector.
    vectors.set(out.subarray(0, size), dest)
  }
  return vectors
}

/** How long the sliced encode holds the thread before it yields: under a third of a 60 Hz frame. */
const SLICE_MS = 5

/**
 * Resolves in a later task. Timers are clamped to 4 ms and throttled in a background tab; a message is not. Each call
 * opens its own channel: Node delivers a message sent from a port's own handler before timers and I/O get a turn. The
 * open port keeps a Node process alive until the message arrives, and closing it releases both ports.
 */
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel()
    const arrive = () => {
      port1.close()
      resolve()
    }
    port1.addEventListener('message', arrive, { once: true })
    port1.start()
    try {
      port2.postMessage(undefined)
    } catch (error) {
      port1.close()
      throw error
    }
  })
}

/** Work that pauses at each `yield`, and that any number of loads drive to its end together. */
export interface SlicedJob<T> {
  readonly steps: Generator<undefined, T, undefined>
  /** Slices run so far, by any driver. */
  slices: number
  /** Set once, by the slice that ends the work: returns the value or throws the error. */
  outcome?: () => T
}

/**
 * Drives the job to its end and returns its value, or throws its error. A task runs between slices of about
 * `SLICE_MS`. A clock that stands still never ends a slice, and a runtime without a clock or `MessageChannel`,
 * or whose channel throws, runs the job in one stretch.
 *
 * A driver awaits only its own `nextTask()`, never another driver, so an abandoned one stops nobody. It runs a slice
 * only when no other driver ran one while it slept: the drivers then take one slice per round between them, and one of
 * them always goes on.
 */
export async function driveJob<T>(job: SlicedJob<T>): Promise<T> {
  let canYield = typeof MessageChannel !== 'undefined' && typeof performance !== 'undefined'
  // Without a yield to go to, a clock that stands still never ends the slice.
  const now = () => (canYield ? performance.now() : 0)
  let seen = 0
  while (job.outcome === undefined) {
    if (canYield && job.slices !== seen) {
      seen = job.slices
      try {
        await nextTask()
      } catch {
        canYield = false
      }
      continue
    }
    job.slices++
    try {
      const sliceEnd = now() + SLICE_MS
      let step
      do step = job.steps.next()
      while (step.done !== true && now() < sliceEnd)
      if (step.done === true) {
        const { value } = step
        job.outcome = () => value
      }
    } catch (error) {
      job.outcome = () => {
        throw error
      }
    }
  }
  return job.outcome()
}
