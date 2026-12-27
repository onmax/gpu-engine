import { describe, expect, it } from 'vite-plus/test'
import { rankRows, scoreRows } from '../../src/heads/retrieve.ts'
import { retrieveTrain, scoreBackward } from '../../src/heads/retrieve.train.ts'
import { plan } from '../../src/kit/plan.ts'
import { decode, dequantize } from '../../src/kit/weights.ts'
import { encodeTable } from '../../src/runtime/encode-table.ts'
import { createRandom } from '../../src/kit/rng.ts'
import { adamStep, createAdam } from '../../src/train/adam.ts'
import { sharedData } from '../../examples/document-search/shared.ts'
import { createIndex, frozen, subwords, terms } from '../../examples/document-search/search.ts'

const file = decode(frozen)
const model = plan(file.definition)
const weights = dequantize(file, model)
function vectorOf(text: string) {
  return encodeTable(model, weights, [{ id: 'row', text: terms(text).join(' ') }]).vectors
}

function near(a: string, b: string) {
  if (a === b) return true
  const [short, long] = a.length <= b.length ? [a, b] : [b, a]
  if (short.length < 4 || long.length - short.length > 1) return false
  return Array.from(long, (_, i) => i).some(
    (i) =>
      long.slice(0, i) === short.slice(0, i) && long.slice(i + 1) === short.slice(i + short.length - long.length + 1),
  )
}

// The same search written straight from its definition: every word is compared and every ranking sorts every section.
function direct(texts: string[], query: string) {
  const documents = texts.map(terms)
  const n = documents.length
  const total = documents.flat().length
  const order = (scores: ArrayLike<number>) =>
    Array.from({ length: n }, (_, id) => id).toSorted((a, b) => scores[b]! - scores[a]!)
  const scores = new Float64Array(n)
  for (const term of terms(query)) {
    for (const word of [...new Set(documents.flat())].filter((entry) => near(entry, term)).toSorted()) {
      const counts = documents.map((words) => words.filter((entry) => entry === word).length)
      const df = counts.filter((count) => count > 0).length
      const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5))
      for (const [id, tf] of counts.entries()) {
        const length = (documents[id]!.length * n) / total
        scores[id] = scores[id]! + ((word === term ? 1 : 0.5) * idf * tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * length))
      }
    }
  }
  const lexical = order(scores).filter((id) => scores[id]! > 0)
  const wanted = vectorOf(query)
  const dots = texts.map((text) => Math.fround(vectorOf(text).reduce((sum, value, i) => sum + wanted[i]! * value, 0)))
  const neural = order(dots)
  const fused = Array.from({ length: n }, (_, id) => {
    const tower = 1 / (11 + neural.indexOf(id))
    return lexical.includes(id) ? 1 / (11 + lexical.indexOf(id)) + tower : tower
  })
  const filled = [...lexical, ...neural.filter((id) => !lexical.includes(id))]
  return { lexical, neural, hybrid: order(fused), filled, best: lexical.length > 0 ? scores[lexical[0]!]! : 0 }
}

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
  it('gives the rankings and score of a direct computation after builds and mixed edits', () => {
    const random = createRandom(7)
    const pick = (from: string[]) => from[Math.floor(random() * from.length)]!
    // Words one edit apart, repeated words, short words and equal sections, so ties and fuzzy matches are common.
    const vocabulary = terms(
      'mare pare rare tare stare mares are is a to export exports report open opens settings theme',
    )
    const section = () => Array.from({ length: Math.floor(random() * 6) }, () => pick(vocabulary)).join(' ')
    const queries = [
      '',
      'zzzzzz',
      'is',
      'ware',
      'exprt setings',
      'opem teme opem',
      'mare mare pare report',
      vocabulary.join(' '),
    ]
    // The library ranks short tables with a comparison sort and tables of 64 rows or more by their bits.
    for (const size of [1, 100]) {
      const texts = Array.from({ length: size }, section)
      const index = createIndex(texts, frozen)
      for (let round = 0; round < 6; round++) {
        for (const query of queries) expect(index.search(query)).toEqual(direct(texts, query))
        for (let edit = 0; edit < 10; edit++) {
          const text = section()
          if (random() < 0.4) {
            index.append(text)
            texts.push(text)
          } else {
            const id = Math.floor(random() * texts.length)
            index.replace(id, text)
            texts[id] = text
          }
        }
      }
      for (const query of queries) {
        const { lexical, neural, hybrid } = index.search(query)
        expect([index.lexical(query), index.neural(query), index.hybrid(query)]).toEqual([lexical, neural, hybrid])
      }
    }
  })
  it('writes a word out with its trigrams and keeps short words whole', () => {
    expect(subwords('Is login')).toBe('is login \u00f8lo log ogi gin in\u00f8')
    expect(subwords('the')).toBe('the \u00f8th the he\u00f8')
    expect(subwords('')).toBe('')
    expect(subwords('a to! be?')).toBe('a to be')
  })

  it('matches exact edit-distance-1 rules, rejects transpositions and short fuzzy terms, and cleans removed delete buckets', () => {
    const texts = [
      'from form abcd book settings',
      'cat dog the is',
      'bare dare fare export',
      'bookkeeper coffee mississippi',
    ]
    const index = createIndex(texts, frozen)

    // Pre-build mutations (before deletes map is lazily materialized)
    index.append('temporary unique word')
    texts.push('temporary unique word')
    index.replace(4, 'stable alpha beta')
    texts[4] = 'stable alpha beta'

    const probeQueries = [
      '',
      'zzzzzz',
      'xx',
      // Exact short terms work; 1-edit neighbors of short terms must not match.
      'cat',
      'bat',
      'cats',
      'at',
      // Substitutions, insertions, deletions, and duplicate-letter edits.
      'setings',
      'seettings',
      'setting',
      'settinxs',
      'baok',
      'boook',
      'bok',
      'ware',
      'exports',
      'exprt',
      'bokkeeper',
      'cofee',
      // Transpositions are edit distance 2 under near() and must not match.
      'acbd',
      'boko',
      'frmo',
      'exprot',
    ]
    for (const query of probeQueries) {
      expect(index.search(query)).toEqual(direct(texts, query))
    }
    // Specifically verify transposition does not match 'abcd' or 'book'.
    expect(index.lexical('acbd')).toEqual([])
    expect(index.lexical('boko')).toEqual([])
    // Specifically verify short word 1-edit does not match 'cat'.
    expect(index.lexical('bat')).toEqual([])
    expect(index.lexical('cats')).toEqual([])

    // Post-build mutations that remove words completely and empty their delete buckets.
    index.replace(0, 'replacement only')
    texts[0] = 'replacement only'
    index.replace(3, 'fresh terms here')
    texts[3] = 'fresh terms here'
    index.append('abcd settings bookkeeper')
    texts.push('abcd settings bookkeeper')

    for (const query of [...probeQueries, 'replacement', 'replacements', 'fresh', 'fres', 'only']) {
      const actual = index.search(query)
      expect(actual).toEqual(direct(texts, query))
      expect(index.lexical(query)).toEqual(actual.lexical)
      expect(index.neural(query)).toEqual(actual.neural)
      expect(index.hybrid(query)).toEqual(actual.hybrid)
    }
  })

  it('preserves neural radix-sort tie-breaking with -0/+0 scores and hybrid matched/unmatched RRF ties on n >= 64', () => {
    // 80 docs crosses the radix-sort threshold (64) and creates exact ties (including 0/-0 and RRF 1/22 + 1/22 === 1/11).
    const texts = Array.from({ length: 80 }, (_, i) => {
      if (i === 11) return 'signal unique'
      if (i % 7 === 0) return ''
      return i % 2 === 0 ? 'export document' : 'open settings'
    })
    const index = createIndex(texts, frozen)
    const size = model.outWidth
    const tableVectors = new Float32Array(texts.length * size)
    for (const [i, text] of texts.entries()) tableVectors.set(vectorOf(text), i * size)
    const names = texts.map((_, i) => String(i))

    // Zero matrix and negated identity matrix exercise +0, -0, negative, and positive float32 scores.
    const zeroMatrix = new Float32Array(size * size)
    const negIdentity = Float32Array.from({ length: size * size }, (_, i) => (i % (size + 1) === 0 ? -1 : 0))
    for (const matrix of [undefined, zeroMatrix, negIdentity]) {
      for (const query of ['export', 'signal', 'open settings', 'unmatched']) {
        const raw = vectorOf(query)
        const projected = matrix ? scoreRows(raw, matrix, size, size) : raw
        const expected = rankRows(names, scoreRows(projected, tableVectors, texts.length, size)).map((row) =>
          Number(row.id),
        )
        expect(index.neural(query, matrix)).toEqual(expected)
      }
    }

    // Verify full search (lexical, neural, hybrid, filled, best) matches direct() on 80 docs.
    for (const query of ['export', 'signal', 'export settings', 'zzzzzz']) {
      expect(index.search(query)).toEqual(direct(texts, query))
    }
  })

  it('matches reference scoreBackward output in adapt()', () => {
    const texts = [
      'export document report',
      'open settings preferences',
      'switch color theme',
      'save local backup',
      'clear browsing history',
    ]
    const index = createIndex(texts, frozen)
    const examples = [
      { input: 'download pdf', gold: ['0'] },
      { input: 'dark mode', gold: ['2', '1'] },
      { input: 'wipe cache', gold: ['4'] },
    ]
    const actual = index.adapt(examples)

    const size = model.outWidth
    const vectors = new Float32Array(texts.length * size)
    for (const [i, text] of texts.entries()) vectors.set(vectorOf(text), i * size)
    const expected = Float32Array.from({ length: size * size }, (_, i) => Number(i % (size + 1) === 0))
    const optimizer = createAdam(expected.length)
    const pairs = examples.map(({ input, gold }) => ({
      query: encodeTable(model, weights, [{ id: 'row', text: input }]).vectors,
      ids: Int32Array.from(gold.map(Number)),
    }))
    let step = 0
    for (let epoch = 0; epoch < 10; epoch++) {
      for (const { query, ids } of pairs) {
        const projected = scoreRows(query, expected, size, size)
        const scores = scoreRows(projected, vectors, texts.length, size)
        const { dLogits } = retrieveTrain.loss({ kind: 'retrieve', size }, scores, ids, 1)
        const { dQuery } = scoreBackward(projected, vectors, texts.length, size, dLogits)
        const { dTable } = scoreBackward(query, expected, size, size, dQuery)
        adamStep(optimizer, expected, dTable, ++step, 0.001)
      }
    }
    expect(actual).toEqual(expected)
  })
})
