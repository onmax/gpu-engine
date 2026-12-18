import { describe, expect, it } from 'vite-plus/test'
import { groupPairs, parsePairs, withoutDev } from '../../examples/document-search/corpus.ts'

function words(prefix: string, count: number) {
  return Array.from({ length: count }, (_, i) => `${prefix}${String.fromCharCode(97 + (i % 26))}`).join(' ')
}

describe('document search corpus', () => {
  it('parses valid JSONL pairs and skips blank lines', () => {
    const jsonl = [
      JSON.stringify({ query: 'Reset password?', text: 'Open account settings to reset your password.' }),
      '',
      '   ',
      JSON.stringify({ query: 'Export CSV', text: 'Choose File then Export to save a CSV copy.' }),
      '',
    ].join('\r\n')

    expect(parsePairs(jsonl)).toEqual([
      { query: 'Reset password?', text: 'Open account settings to reset your password.' },
      { query: 'Export CSV', text: 'Choose File then Export to save a CSV copy.' },
    ])
  })

  it.each([
    ['malformed JSON', '{"query": "SECRET_MALFORMED_SENTINEL", bad}'],
    ['non-object JSON', '["SECRET_ARRAY_SENTINEL", "other text"]'],
    ['null JSON', 'null'],
    ['missing text field', '{"query": "SECRET_MISSING_TEXT"}'],
    ['non-string query', '{"query": 42, "text": "SECRET_BAD_QUERY_TYPE"}'],
    ['query without words', '{"query": "12345 ???", "text": "SECRET_NO_QUERY_WORDS"}'],
    ['text without words', '{"query": "SECRET_NO_TEXT_WORDS", "text": "999 ---"}'],
  ])('throws with line number and without content on %s', (_label, badLine) => {
    const valid = JSON.stringify({ query: 'hello world', text: 'valid passage text' })
    const input = `${valid}\n\n${badLine}\n${valid}\n`

    let thrown: unknown
    try {
      parsePairs(input)
    } catch (error) {
      thrown = error
    }
    if (!(thrown instanceof Error)) {
      expect.unreachable('expected parsePairs to throw an Error')
    }
    expect(thrown.message).toContain('3')
    expect(thrown.message).not.toContain('SECRET_')
    expect(thrown.message).not.toContain(badLine)
  })

  it('normalizes, cuts to 32 words, deduplicates texts, and groups multi-gold queries in first-seen order', () => {
    const shared32 = words('p', 32)
    const longQuery32 = words('q', 32)

    const grouped = groupPairs([
      { query: 'Reset Password!', text: `${shared32} extra alpha` },
      { query: 'save file 2026', text: 'Export File: save a copy.' },
      { query: 'reset, password?', text: `${shared32} different tail` },
      { query: 'RESET password', text: 'Recover Account via email.' },
      { query: `${longQuery32} tailone`, text: 'Export file! Save a copy' },
      { query: `${longQuery32} tailtwo`, text: 'Third Passage Here.' },
    ])

    expect(grouped.table).toEqual([
      { id: '0', text: shared32 },
      { id: '1', text: 'export file save a copy' },
      { id: '2', text: 'recover account via email' },
      { id: '3', text: 'third passage here' },
    ])
    expect(grouped.rows).toEqual([
      { input: 'reset password', gold: ['0', '2'] },
      { input: 'save file', gold: ['1'] },
      { input: longQuery32, gold: ['1', '3'] },
    ])
  })

  it('handles empty input in groupPairs', () => {
    expect(groupPairs([])).toEqual({ table: [], rows: [] })
  })

  it('drops train pairs whose normalized query or text appears in dev', () => {
    const shared32 = words('t', 32)
    const dev = [
      { query: 'How to Restart?', text: `${shared32} dev suffix` },
      { query: 'Change Theme', text: 'Open preferences and pick dark mode.' },
    ]
    const train = [
      { query: 'how to restart!', text: 'Unrelated passage kept? No, query overlaps.' },
      { query: 'Unrelated query', text: `${shared32} train suffix` },
      { query: 'Install CLI', text: 'Run the installer from the terminal.' },
      { query: 'Switch color mode', text: 'open preferences, and pick dark mode!' },
      { query: 'Check version', text: 'Print the current release number.' },
    ]

    expect(withoutDev(train, dev)).toEqual([
      { query: 'Install CLI', text: 'Run the installer from the terminal.' },
      { query: 'Check version', text: 'Print the current release number.' },
    ])
    expect(withoutDev(train, [])).toEqual(train)
    expect(withoutDev([], dev)).toEqual([])
  })
})
