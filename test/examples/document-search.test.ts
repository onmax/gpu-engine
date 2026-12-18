import { describe, expect, it } from 'vite-plus/test'
import { sharedData } from '../../examples/document-search/shared.ts'
import { createIndex, frozen, subwords, terms } from '../../examples/document-search/search.ts'

describe('document search experiment', () => {
  const rows = ['export document', 'open settings', 'switch theme']
  it('keeps the shared checkpoint queries out of training', () => {
    const inputs = new Set<string>(sharedData.train.map((row) => row.input))
    expect(sharedData.dev.every((row) => !inputs.has(row.input))).toBe(true)
    expect(sharedData.train.length).toBe(2 * sharedData.table.length)
  })
  it('fits a query map without changing the frozen ranking or stored index', () => {
    const index = createIndex(rows, frozen)
    const before = index.search('print')
    const second = before.neural[1]!
    const map = index.adapt([{ input: 'print', gold: [String(second)] }])
    expect(index.neural('print', map)[0]).toBe(second)
    expect(map.byteLength).toBe(16 * 16 * 4)
    expect(map.every(Number.isFinite)).toBe(true)
    expect(index.search('print')).toEqual(before)
    index.append('backup')
    expect(index.search('print', map)).toEqual(createIndex([...rows, 'backup'], frozen).search('print', map))
  })
  it('handles punctuation and a missing letter', () => {
    expect(terms('Open-Settings!')).toEqual(['open', 'settings'])
    expect(createIndex(rows, frozen).search('setings').lexical[0]).toBe(1)
  })
  it('normalizes published sections and queries alike', () => {
    const index = createIndex(rows, frozen)
    index.replace(1, 'OPEN-Settings!')
    expect(index.search('Open Settings!')).toEqual(createIndex(rows, frozen).search('open settings'))
  })
  it('adds a publication without retraining', () => {
    const index = createIndex(rows, frozen)
    const page = 'save a backup'
    index.append(page)
    expect(index.search('backup')).toEqual(createIndex([...rows, page], frozen).search('backup'))
    expect(index.search('backup').lexical[0]).toBe(rows.length)
  })
  it('keeps fuzzy ties stable when replacement changes the vocabulary order', () => {
    const shared = 'mare pare rare tare'
    const updated = 'bare dare fare mare'
    const index = createIndex(['other', shared], frozen)
    index.replace(0, updated)
    expect(index.search('ware')).toEqual(createIndex([updated, shared], frozen).search('ware'))
  })
  it('replaces contributions to both rankings without retraining', () => {
    const index = createIndex(rows, frozen)
    const changed = ['clear saved history', ...rows.slice(1)]
    index.replace(0, changed[0]!)
    const rebuilt = createIndex(changed, frozen)
    for (const query of ['history', 'export', 'open settings']) {
      expect(index.search(query)).toEqual(rebuilt.search(query))
    }
    expect(index.search('history').lexical[0]).toBe(0)
  })
  it('fills in after BM25 with the tower order, and reports how strong the first match is', () => {
    const index = createIndex(rows, frozen)
    const hit = index.search('settings')
    expect(hit.lexical).toEqual([1])
    expect(hit.filled).toEqual([1, ...hit.neural.filter((id) => id !== 1)])
    expect(hit.best).toBeGreaterThan(0)
    const miss = index.search('print')
    expect(miss.lexical).toEqual([])
    expect(miss.filled).toEqual(miss.neural)
    expect(miss.best).toBe(0)
  })
  it('writes a word out with its trigrams and keeps short words whole', () => {
    expect(subwords('Is login')).toBe('is login \u00f8lo log ogi gin in\u00f8')
    expect(subwords('the')).toBe('the \u00f8th the he\u00f8')
  })
})
