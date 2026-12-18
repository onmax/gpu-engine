// Reads the JSON files the harness writes (report.json, parity.json, gate.json, data.lock.json, data rows) against a
// valibot schema. Each caller turns a failure into one diagnostic code; this file only names where the value is wrong.

import * as v from 'valibot'

/** The checked value, or where it is wrong: `undefined` when the text is not JSON, `''` for the root, else a field such as `gate[0].code`. */
export type JsonResult<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly field?: string }

/** `text` parsed as JSON and checked against `schema`, stopping at the first wrong field. */
export function readJson<T>(schema: v.GenericSchema<unknown, T>, text: string): JsonResult<T> {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    return { ok: false }
  }
  const result = v.safeParse(schema, value, { abortEarly: true })
  if (result.success) return { ok: true, value: result.output }
  return { ok: false, field: fieldOf(result.issues[0].path) }
}

function fieldOf(path: readonly v.IssuePathItem[] | undefined): string {
  let field = ''
  for (const item of path ?? []) {
    const key: unknown = item.key
    if (typeof key === 'number') field += `[${key}]`
    else field += field === '' ? String(key) : `.${String(key)}`
  }
  return field
}

// valibot's `object` accepts arrays; a JSON array is never one of these files' objects.
const notArray = v.check<unknown>((value) => !Array.isArray(value))

/** `v.object` that refuses an array. Unknown keys are dropped. */
export function object<const Entries extends v.ObjectEntries>(entries: Entries) {
  return v.pipe(v.unknown(), notArray, v.object(entries))
}

/** `v.strictObject` that refuses an array: an unknown key is wrong. */
export function strictObject<const Entries extends v.ObjectEntries>(entries: Entries) {
  return v.pipe(v.unknown(), notArray, v.strictObject(entries))
}

/** Validates every own JSON map key, including names filtered by `v.record`. */
export function record<const Value extends v.GenericSchema>(value: Value) {
  return v.pipe(
    v.custom<Record<string, unknown>>((input) => typeof input === 'object' && input !== null && !Array.isArray(input)),
    v.rawTransform(({ dataset, addIssue, NEVER }) => {
      const entries: [string, v.InferOutput<Value>][] = []
      for (const [key, input] of Object.entries(dataset.value)) {
        const result = v.safeParse(value, input, { abortEarly: true })
        if (!result.success) {
          addIssue({
            path: [
              { type: 'object', origin: 'value', input: dataset.value, key, value: input },
              ...(result.issues[0].path ?? []),
            ],
          })
          return NEVER
        }
        entries.push([key, result.output])
      }
      return Object.fromEntries(entries)
    }),
  )
}

/** A hex SHA-256. */
export const sha256Hex = v.pipe(v.string(), v.regex(/^[0-9a-f]{64}$/u))

/** A finite number. */
export const finite = v.pipe(v.number(), v.finite())

/** A seed: any safe integer, the rule `defineEval` checks `train.seeds` with. */
export const safeSeed = v.pipe(v.number(), v.safeInteger())

/** A non-negative integer. */
export const nonNegativeInteger = v.pipe(v.number(), v.integer(), v.minValue(0))
