// models/month-range: ranges written by hand for December 2026, through the entry that ships as `gpu-engine/month-range`.

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'
import { load, resolve } from '../../models/month-range/src/index.ts'
import type { Loaded, MonthRange } from '../../models/month-range/src/index.ts'

const now = { year: 2026, month: 12 }
const expected: readonly (readonly [text: string, range: string])[] = [
  ['last 6 months', 'start 2026-07, end 2026-12'],
  ['next 12 months', 'end 2027-12'],
  ['last 12 and next 12 months', 'start 2025-12, end 2027-12'],
  ['past year', 'start 2026-01, end 2026-12'],
  ['Q3 2026', 'start 2026-07, end 2026-09'],
  ['q1 27', 'start 2027-01, end 2027-03'],
  ['H2 2026', 'start 2026-07, end 2026-12'],
  ['2026', 'start 2026-01, end 2026-12'],
  ['2026-2027', 'start 2026-01, end 2027-12'],
  ['2026-27', 'start 2026-01, end 2027-12'],
  ['2026-12', 'month 2026-12'],
  ['2026-01 to 2026-06', 'start 2026-01, end 2026-06'],
  ['01/2026 - 06/2026', 'start 2026-01, end 2026-06'],
  ['1/26 - 6/26', 'start 2026-01, end 2026-06'],
  ["Jan '26 - 06/27", 'start 2026-01, end 2027-06'],
  ['Jan 26 - 06/27', 'start 2026-01, end 2027-06'],
  ['Jan 26 - 13/27', 'null'],
  ['Mar–Aug 2026', 'start 2026-03, end 2026-08'],
  ['mar to jun 2026', 'start 2026-03, end 2026-06'],
  ['oct 2025 to october 2026', 'start 2025-10, end 2026-10'],
  ['Q1-Q3 2026', 'start 2026-01, end 2026-09'],
  ['2026 Q1-Q3', 'start 2026-01, end 2026-09'],
  ['H1-H2 2026', 'start 2026-01, end 2026-12'],
  ['FY26', 'start 2026-01, end 2026-12'],
  ['FY2026', 'start 2026-01, end 2026-12'],
  ["jan '26 - jun '26", 'start 2026-01, end 2026-06'],
  ['between mar and aug 2026', 'start 2026-03, end 2026-08'],
  ['since mar 2025', 'start 2025-03'],
  ['until summer 2027', 'end 2027-08'],
  ['since last year', 'start 2025-01'],
  ['until next year', 'end 2027-12'],
  ['may 26', 'month 2026-05'],
  ['12/2026', 'month 2026-12'],
  ['ytd', 'start 2026-01, end 2026-12'],
  ['year to date', 'start 2026-01, end 2026-12'],
  ['this year', 'start 2026-01, end 2026-12'],
  ['next year', 'start 2027-01, end 2027-12'],
  ['last year to next year', 'start 2025-01, end 2027-12'],
  ['this year to next year', 'start 2026-01, end 2027-12'],
  ['full history', 'open'],
  ['septmber 2026', 'month 2026-09'],
  ['esptember 2026', 'month 2026-09'],
  ['febuary 2026', 'month 2026-02'],
  ['decemebr 2026', 'month 2026-12'],
  ['last 2 quarterx', 'start 2026-07, end 2026-12'],
  ['last 6 monthx', 'start 2026-07, end 2026-12'],
  ['3 mo', 'start 2026-10, end 2026-12'],
  ['-6m', 'start 2026-07, end 2026-12'],
  ['+6m', 'end 2027-06'],
  ['6 months forward', 'end 2027-06'],
  ['6 months ahead', 'end 2027-06'],
  ['6 months ago', 'start 2026-07, end 2026-12'],
  ['rolling 12 months', 'start 2026-01, end 2026-12'],
  ['all 6 months', 'start 2026-07, end 2026-12'],
  ['all of 2026', 'start 2026-01, end 2026-12'],
  ['last six months', 'start 2026-07, end 2026-12'],
  ['last fifteen months', 'start 2025-10, end 2026-12'],
  ['last twenty-four months', 'start 2025-01, end 2026-12'],
  ['last fifty months', 'start 2022-11, end 2026-12'],
  ['last sixty months', 'start 2022-01, end 2026-12'],
  ['last twenty-five months', 'start 2024-12, end 2026-12'],
  ['next fifty two months', 'end 2031-04'],
  ['last thirty-six months', 'start 2024-01, end 2026-12'],
  ['jan26-jun26', 'start 2026-01, end 2026-06'],
  ['nov to feb 2027', 'start 2026-11, end 2027-02'],
  ['jan to winter 2026', 'start 2026-01, end 2027-02'],
  ['winter 2026', 'start 2026-12, end 2027-02'],
  ['mar 2025 to now', 'start 2025-03, end 2026-12'],
  ['last month', 'month 2026-11'],
  ['next quarter', 'start 2027-01, end 2027-03'],
  ['last 6 months to dec 2027', 'start 2026-06, end 2027-12'],
  ['full year', 'start 2026-01, end 2026-12'],
  ['the whole year', 'start 2026-01, end 2026-12'],
  ['entire year', 'start 2026-01, end 2026-12'],
  ['this fiscal year', 'start 2026-01, end 2026-12'],
  ['full quarter', 'start 2026-10, end 2026-12'],
  ['whole year 2025', 'start 2025-01, end 2025-12'],
  ['all years', 'open'],
  ['last 120 months', 'start 2017-01, end 2026-12'],
  ['next 500 months', 'end 2068-08'],
  ['120 months ago', 'start 2017-01, end 2026-12'],
  ['last eighty-four months', 'start 2020-01, end 2026-12'],
  ['6 months from now', 'end 2027-06'],
  ['from now to june 2027', 'start 2026-12, end 2027-06'],
  ['01.2026 - 06.2026', 'start 2026-01, end 2026-06'],
  // Invalid ranges, out-of-range dates, zero counts, and non-range false positives
  ['past 0 months', 'null'],
  ['next 0 months', 'null'],
  ['past 0 years', 'null'],
  ['2026-00', 'null'],
  ['2026-13', 'null'],
  ['2026-13 to 2027-01', 'null'],
  ['2026-01 to 2026-00', 'null'],
  ['next zero quarters', 'null'],
  ['01/2026 to 13/2026', 'null'],
  ['00/2026 to 06/2026', 'null'],
  ['2027 to 2025', 'null'],
  ['dec 2026 to jan 2026', 'null'],
  ['13/2026', 'null'],
  ['00/2026', 'null'],
  ['next 1.5 years', 'null'],
  ['last 2,5 years', 'null'],
  ['last 1.23456 years', 'null'],
  ['last 90 days', 'null'],
  ['last two weeks', 'null'],
  ['2 bears', 'null'],
  ['orange', 'null'],
  ['pending 2026', 'start 2026-01, end 2026-12'],
  ['sku 42', 'null'],
  ['order 12', 'null'],
  ['hello world', 'null'],
  ['', 'null'],
]

function show(range: MonthRange | null): string {
  if (range === null) return 'null'
  const parts = Object.entries(range).map(([key, at]) => `${key} ${at.year}-${String(at.month).padStart(2, '0')}`)
  return parts.length === 0 ? 'open' : parts.join(', ')
}

describe('gpu-engine/month-range', () => {
  let model: Loaded

  beforeAll(async () => {
    model = await load({ backend: 'cpu' })
  })

  afterAll(async () => {
    await model.destroy()
  })

  it.each(expected)('reads %j as %s', async (text, range) => {
    const [error, result] = await model.run(text)
    if (error) throw new Error(`${error.code}: ${error.message}`)
    expect(show(resolve(result, now))).toBe(range)
  })

  it('counts back past year 0 without a month 0', () => {
    const result = { past: 24325, future: null, parts: [], open: null, ytd: false, all: false }
    expect(show(resolve(result, now))).toBe('start -1-12, end 2026-12')
  })
})
