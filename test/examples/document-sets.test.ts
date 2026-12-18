import { describe, expect, it } from 'vite-plus/test'
import {
  headingRows,
  pickCut,
  readProbes,
  sectionText,
  signTest,
  splitSections,
} from '../../examples/document-search/sets.ts'

const markdown = [
  'intro words',
  '## Install the CLI',
  'Run the installer once.',
  '### Details',
  'More text.',
  '## Usage',
  'Call it.',
  '## Usage',
  '',
].join('\n')

function line(heading: string, query: string) {
  return JSON.stringify({ heading, group: 'keywords', query })
}

describe('document search evaluation sets', () => {
  const sections = splitSections(markdown)
  it('splits a page at level-two headings only', () => {
    expect(sections.map((section) => section.title.join(' '))).toEqual(['install the cli', 'usage', 'usage'])
    expect(sectionText(sections[0]!, 5)).toBe('install the cli run the')
  })
  it('lists every section a heading or a longer heading word names', () => {
    expect(headingRows(sections)).toEqual([
      { input: 'install the cli', gold: ['0'] },
      { input: 'install', gold: ['0'] },
      { input: 'usage', gold: ['1', '2'] },
    ])
  })
  it('binds a query to the one section of its heading and leaves out fitted queries', () => {
    const fitted = new Set(['install'])
    expect(
      readProbes(
        [line('Install the CLI', 'set up'), '', line('install the cli!', 'Install')].join('\n'),
        sections,
        fitted,
      ),
    ).toEqual({
      probes: [{ group: 'keywords', query: 'set up', expected: 0 }],
      excluded: 1,
    })
    expect(() => readProbes(line('Usage', 'call'), sections, fitted)).toThrow('2 sections')
    expect(() => readProbes(line('Missing', 'call'), sections, fitted)).toThrow('0 sections')
  })
  it('computes the exact two-sided sign test', () => {
    expect(signTest(0, 0)).toBe(1)
    expect(signTest(5, 5)).toBe(1)
    expect(signTest(8, 2)).toBeCloseTo(0.109375, 10)
    expect(signTest(0, 6)).toBeCloseTo(0.03125, 10)
  })
  it('picks the lowest cut with the most right answers, and none when fusion never helps', () => {
    const rows = [
      { best: 0, lexical: false, fused: true },
      { best: 3, lexical: false, fused: true },
      { best: 5, lexical: true, fused: false },
      { best: 9, lexical: true, fused: true },
    ]
    expect(pickCut(rows, [0, 2, 4, 6, 10])).toBe(4)
    expect(pickCut([{ best: 0, lexical: true, fused: false }], [0, 2])).toBe(-1)
  })
})
