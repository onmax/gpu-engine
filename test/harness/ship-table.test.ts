// The ship check that a packed file holds every row of a retrieve head's table (SPEC.md section 6, Ship): the rows
// `missingTableRows` returns are the rows a search of every packed file for every row does not find.

import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { missingTableRows, renderTable, tableRowText } from '../../src/harness/build.ts'
import type { TableRow } from '../../src/types.ts'
import { testRandom } from '../helpers/gradcheck.ts'

afterEach(() => {
  vi.restoreAllMocks()
})

/** The definition: a row is missing when no text contains it. */
function searched(rows: readonly TableRow[], texts: readonly string[]): TableRow[] {
  return rows.filter((row) => !texts.some((text) => text.includes(tableRowText(row))))
}

/** Checks `missingTableRows` against the definition and returns how many rows are missing. */
function missing(rows: readonly TableRow[], ...texts: string[]): number {
  const found = missingTableRows(rows, texts)
  expect(found).toEqual(searched(rows, texts))
  return found.length
}

/** `count` rows the build writes in double quotes, with escapes. */
function table(count: number, prefix: string): TableRow[] {
  return Array.from({ length: count }, (_, index) => ({ id: `${prefix}-${index}`, text: `it's "row" ${index}` }))
}

const plain: TableRow[] = Array.from({ length: 40 }, (_, index) => ({ id: `row-${index}`, text: `open file ${index}` }))

const odd: TableRow[] = [
  { id: 'a', text: 'b' },
  { id: 'a', text: 'b' },
  { id: 'a', text: 'bb' },
  { id: 'aa', text: 'b' },
  { id: 'empty', text: '' },
  { id: "it's", text: 'say "hi"' },
  { id: 'both', text: `'"'"` },
  { id: 'slash', text: 'ends in a backslash \\' },
  { id: 'slashes\\\\', text: '\\"\\\\"' },
  { id: 'lines', text: 'one\ntwo\r\nthree\u2028four\u2029' },
  { id: 'control', text: 'tab\t nul\0 bell\u0007' },
  { id: 'unicode', text: 'café cafe\u0301 日本語 👩‍👩‍👧 \u{1F600}' },
  { id: 'surrogate', text: 'lone \uD800 half' },
  { id: 'surrogate quoted', text: "lone \uD800 half's" },
  { id: 'comma', text: "', text: '" },
  { id: 'spaces ', text: '  padded  ' },
  // Rows whose text holds another row, whole, cut short or nested once more.
  { id: 'holds', text: "{ id: 'inner', text: 'row' }" },
  { id: 'inner', text: 'row' },
  { id: 'cut', text: "{ id: 'a', text: 'b" },
  { id: 'start', text: '{ id: ' },
  { id: 'nested', text: `{ id: 'x', text: "{ id: 'a', text: 'b' }" }` },
  { id: 'x', text: "{ id: 'a', text: 'b' }" },
]

const rows = [...plain, ...odd]
const module = renderTable('data/table.jsonl', rows)
const lines = module.split('\n')

describe('missingTableRows', () => {
  it('finds every row of the module the build writes', () => {
    expect(missing(rows, module)).toBe(0)
    expect(missing(rows, 'export {}\n', module)).toBe(0)
    for (const row of odd) expect(missing([row], tableRowText(row))).toBe(0)
  })

  it('finds the rows whatever the layout around them', () => {
    expect(missing(rows, lines.toReversed().join('\n'))).toBe(0)
    expect(missing(rows, module.replaceAll('\n', '\r\n'))).toBe(0)
    expect(missing(rows, module.replaceAll('\n', ''))).toBe(0)
    expect(missing(rows, rows.map(tableRowText).join(''))).toBe(0)
    expect(missing(rows, `const a = [${rows.map(tableRowText).join(',')}]`)).toBe(0)
    const half = lines.length / 2
    expect(missing(rows, lines.slice(0, half).join('\n'), lines.slice(half).join('\n'))).toBe(0)
  })

  it('returns the rows of an altered module that no file holds, in table order', () => {
    expect(missingTableRows(plain, [renderTable('t', plain.toSpliced(3, 2))])).toEqual(plain.slice(3, 5))
    expect(missing(plain, module.replaceAll("'row-1", "'rox-1"))).toBe(11)
    expect(missing(plain, module.replaceAll('{ id: ', '{id:').replaceAll(', text: ', ',text:'))).toBe(plain.length)
    expect(missing(plain, module.replaceAll("'", '"'))).toBe(plain.length)
    expect(missing(rows, '')).toBe(rows.length)
    expect(missing(rows)).toBe(rows.length)
    expect(missing([], module)).toBe(0)
  })

  it('finds a row inside the text of another row, as a search does', () => {
    const holds = odd.filter(({ id }) => id === 'holds')
    expect(missing([{ id: 'inner', text: 'row' }], renderTable('t', holds))).toBe(0)
    // Inside a quoted string the inner row's own double quotes are escaped, so the text differs.
    const quoted = { id: 'inner', text: "it's" }
    expect(missing([quoted], renderTable('t', [{ id: 'holds', text: tableRowText(quoted) }]))).toBe(1)
  })

  it('agrees with a search when an edit cuts, repeats or drops text anywhere', () => {
    const random = testRandom(11)
    const at = () => Math.floor(random() * module.length)
    for (let count = 0; count < 300; count++) {
      const [from, to, into] = [at(), at(), at()]
      const [low, high] = [Math.min(from, to), Math.max(from, to)]
      missing(rows, module.slice(low, high))
      missing(rows, module.slice(0, low) + module.slice(low + 1 + (count % 9)))
      missing(rows, module.slice(0, into) + module.slice(low, high) + module.slice(into))
    }
  })

  it('agrees with a search on every short mix of the pieces a row is made of', () => {
    const pieces = ['{ id: ', ', text: ', ' }', "'", '"', '\\', 'a', "'a'", '"a\'"', "{ id: 'a', text: 'a' }"]
    const wanted = ['a', "a'", '', '\\', '"', "'"].flatMap((id) => ['a', "a'", '', '\\'].map((text) => ({ id, text })))
    const random = testRandom(5)
    for (let count = 0; count < 4000; count++) {
      const length = 1 + Math.floor(random() * 14)
      missing(wanted, Array.from({ length }, () => pieces[Math.floor(random() * pieces.length)]).join(''))
    }
  })

  it('reads each packed file a fixed number of times, whatever the number of rows and wherever they are', () => {
    const search = vi.spyOn(String.prototype, 'indexOf')
    const includes = vi.spyOn(String.prototype, 'includes')
    /** Characters searched per character of the text. */
    const passes = (wanted: readonly TableRow[], text: string): number => {
      search.mockClear()
      missingTableRows(wanted, [text])
      let read = 0
      for (const [call, [sought, from = 0]] of search.mock.calls.entries()) {
        const found: unknown = search.mock.results[call]?.value
        read += (typeof found === 'number' && found !== -1 ? found + sought.length : text.length) - from
      }
      return read / text.length
    }
    const ratios = [250, 2000].flatMap((count) => {
      const held = table(count, 'held')
      const text = renderTable('t', held)
      return [
        passes(held, text),
        passes(table(count, 'gone'), text),
        passes(held, text.replaceAll('\n', '')),
        passes(table(count, 'gone'), text.replaceAll('\n', '')),
        // Strings that never end: each search stops at the quote of the next start.
        passes(held, '{ id: "'.repeat(count)),
        passes(held, `{ id: 'a', text: "`.repeat(count)),
      ]
    })
    expect(includes).not.toHaveBeenCalled()
    expect(Math.min(...ratios)).toBeGreaterThan(0.5)
    expect(Math.max(...ratios)).toBeLessThan(4)
  })
})
