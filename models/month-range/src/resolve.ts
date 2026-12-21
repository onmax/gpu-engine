// The date arithmetic: a decoded result and the current month give the range. Plain code, no model.
import type { Anchor, Result } from './decode.ts'

export interface YearMonth {
  readonly year: number
  /** 1 to 12. */
  readonly month: number
}

/** A range with either end left open, or one single month. */
export type MonthRange = { readonly start?: YearMonth; readonly end?: YearMonth } | { readonly month: YearMonth }

/** Months since year 0, so adding and comparing months is integer arithmetic. */
type Span = readonly [start: number, end: number]

const index = (at: YearMonth) => at.year * 12 + at.month - 1
const yearMonth = (months: number): YearMonth => ({
  year: Math.floor(months / 12),
  month: (((months % 12) + 12) % 12) + 1,
})

/** The span of an anchor whose year is known: a calendar period, or a part with its year. */
function known(anchor: Anchor, now: number): Span | null {
  if ('unit' in anchor) {
    if (anchor.unit === 'month') return [now + anchor.offset, now + anchor.offset]
    const size = anchor.unit === 'quarter' ? 3 : 12
    const start = now - (now % size) + anchor.offset * size
    return [start, start + size - 1]
  }
  return anchor.year === null ? null : [anchor.year * 12 + anchor.from - 1, anchor.year * 12 + anchor.to - 1]
}

function withYear(anchor: Anchor, year: number, now: number): Span {
  return known('unit' in anchor ? anchor : { ...anchor, year }, now)!
}

/** The spans of one or two anchors. A part without a year takes it from the other part, else from the current year. */
function spans(parts: readonly Anchor[], now: number): Span[] {
  const [first, last] = parts
  if (first === undefined) return []
  const thisYear = Math.floor(now / 12)
  if (last === undefined) return [known(first, now) ?? withYear(first, thisYear, now)]
  let a = known(first, now)
  let b = known(last, now)
  if (a === null && b === null) a = withYear(first, thisYear, now)
  if (a === null && b !== null) {
    // Winter starts in its named year and ends the following February.
    a = withYear(first, Math.floor(b[0] / 12), now)
    if (a[0] > b[1]) a = [a[0] - 12, a[1] - 12]
  }
  if (b === null && a !== null) {
    b = withYear(last, Math.floor(a[0] / 12), now)
    if (b[1] < a[0]) b = [b[0] + 12, b[1] + 12]
  }
  return [a!, b!]
}

/** Null when the text named no range or its start falls after its end. "full history" is `{}`: open at both ends. */
export function resolve(result: Result, now: YearMonth): MonthRange | null {
  const today = index(now)
  if (result.all && result.past === null && result.future === null && result.parts.length === 0) return {}
  if (result.ytd) return { start: { year: now.year, month: 1 }, end: now }
  const startAt = result.past === null ? undefined : today - result.past
  const endAt = result.future === null ? undefined : today + result.future
  const [first, last] = spans(result.parts, today)
  if (first === undefined) {
    if (startAt === undefined && endAt === undefined) return null
    // "last 6 months" is six months with the current one as the last; "next 12 months" leaves the start to the caller.
    if (endAt === undefined) return { start: yearMonth(today - Math.max(result.past! - 1, 0)), end: now }
    return { ...(startAt !== undefined && { start: yearMonth(startAt) }), end: yearMonth(endAt) }
  }
  if (last !== undefined) {
    if (first[0] > last[1]) return null
    return { start: yearMonth(first[0]), end: yearMonth(last[1]) }
  }
  if (startAt !== undefined && endAt !== undefined) {
    if (startAt > endAt) return null
    return { start: yearMonth(startAt), end: yearMonth(endAt) }
  }
  if (startAt !== undefined) {
    if (startAt > first[1]) return null
    return { start: yearMonth(startAt), end: yearMonth(first[1]) }
  }
  if (endAt !== undefined) {
    if (first[0] > endAt) return null
    return { start: yearMonth(first[0]), end: yearMonth(endAt) }
  }
  if (result.open === 'since') return { start: yearMonth(first[0]) }
  if (result.open === 'until') return { end: yearMonth(first[1]) }
  if (first[0] === first[1]) return { month: yearMonth(first[0]) }
  return { start: yearMonth(first[0]), end: yearMonth(first[1]) }
}
