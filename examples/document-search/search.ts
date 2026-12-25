import { readFileSync } from 'node:fs'
import { rankRows, scoreRows } from '../../src/heads/retrieve.ts'
import { retrieveTrain, scoreBackward } from '../../src/heads/retrieve.train.ts'
import { adamStep, createAdam } from '../../src/train/adam.ts'
import { plan } from '../../src/kit/plan.ts'
import { decode, dequantize } from '../../src/kit/weights.ts'
import { encodeTable } from '../../src/runtime/encode-table.ts'

export const frozen = readFileSync(new URL('../command-search/weights.bin', import.meta.url))

export function terms(text: string) {
  return text.toLowerCase().match(/[a-z]+/g) ?? []
}

/** Every word followed by the letter trigrams of the word between two edge marks. Shorter words stay whole. */
export function subwords(text: string) {
  return terms(text)
    .flatMap((word) => {
      if (word.length < 3) return [word]
      const marked = `\u00f8${word}\u00f8`
      return [word, ...Array.from({ length: marked.length - 2 }, (_, i) => marked.slice(i, i + 3))]
    })
    .join(' ')
}

/** The ids by score, highest first, the lower id first on a tie. */
function rank(ids: number[], scores: ArrayLike<number>) {
  return ids.toSorted((a, b) => scores[b]! - scores[a]! || a - b)
}

/** The sections with a score above 0, best first. */
function rankMatches(scores: Float64Array) {
  const matched: number[] = []
  for (let id = 0; id < scores.length; id++) if (scores[id]! > 0) matched.push(id)
  return rank(matched, scores)
}

// Equal terms or one insertion, deletion or substitution for longer words.
function near(a: string, b: string) {
  if (a === b) return true
  if (Math.min(a.length, b.length) < 4 || Math.abs(a.length - b.length) > 1) return false
  let i = 0
  while (a[i] === b[i]) i++
  return a.slice(i + Number(a.length >= b.length)) === b.slice(i + Number(b.length >= a.length))
}

export function createIndex(texts: string[], bytes: Uint8Array) {
  const file = decode(bytes)
  const model = plan(file.definition)
  const weights = dequantize(file, model)
  // A tower trained on subwords reads every text and query the same way.
  const pieces = file.definition.name.endsWith('subwords') ? subwords : (text: string) => text
  const vector = (text: string) => encodeTable(model, weights, [{ id: 'row', text: pieces(text) }]).vectors
  const size = model.outWidth
  let vectors = new Float32Array(texts.length * size)
  const postings = new Map<string, Map<number, number>>()
  const documents: string[][] = []
  // Each section's id as text, the form the library's ranking takes.
  const names: string[] = []
  let total = 0

  function replace(id: number, text: string) {
    const before = documents[id] ?? []
    for (const word of before) {
      const hits = postings.get(word)
      hits?.delete(id)
      if (hits?.size === 0) postings.delete(word)
    }
    const words = terms(text)
    documents[id] = words
    names[id] = String(id)
    total += words.length - before.length
    for (const word of words) {
      const hits = postings.get(word) ?? new Map<number, number>()
      hits.set(id, (hits.get(id) ?? 0) + 1)
      postings.set(word, hits)
    }
    vectors.set(vector(words.join(' ')), id * size)
  }
  texts.forEach((text, id) => replace(id, text))

  function append(text: string) {
    if (documents.length * size === vectors.length) {
      const expanded = new Float32Array(Math.max(size, vectors.length * 2))
      expanded.set(vectors)
      vectors = expanded
    }
    replace(documents.length, text)
  }

  function lexicalScores(query: string) {
    const n = documents.length
    const scores = new Float64Array(n)
    const words = terms(query)
    for (const term of words) {
      // Keep floating-point addition order independent of the edit history.
      const matches = [...postings.keys()].filter((word) => near(word, term)).toSorted()
      for (const word of matches) {
        const hits = postings.get(word)!
        const idf = Math.log(1 + (n - hits.size + 0.5) / (hits.size + 0.5))
        for (const [id, tf] of hits) {
          const length = (documents[id]!.length * n) / total
          scores[id] = scores[id]! + ((word === term ? 1 : 0.5) * idf * tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * length))
        }
      }
    }
    return scores
  }

  function lexical(query: string) {
    return rankMatches(lexicalScores(query))
  }

  function adapt(examples: { input: string; gold: string[] }[]) {
    const matrix = Float32Array.from({ length: size * size }, (_, i) => Number(i % (size + 1) === 0))
    const optimizer = createAdam(matrix.length)
    const pairs = examples.map(({ input, gold }) => ({ query: vector(input), ids: Int32Array.from(gold.map(Number)) }))
    let step = 0
    for (let epoch = 0; epoch < 10; epoch++) {
      for (const { query, ids } of pairs) {
        const projected = scoreRows(query, matrix, size, size)
        const scores = scoreRows(projected, vectors, documents.length, size)
        const { dLogits } = retrieveTrain.loss({ kind: 'retrieve', size }, scores, ids, 1)
        const { dQuery } = scoreBackward(projected, vectors, documents.length, size, dLogits)
        const { dTable } = scoreBackward(query, matrix, size, size, dQuery)
        adamStep(optimizer, matrix, dTable, ++step, 0.001)
      }
    }
    return matrix
  }

  function neural(query: string, matrix?: Float32Array) {
    const raw = vector(terms(query).join(' '))
    const projected = matrix ? scoreRows(raw, matrix, size, size) : raw
    return rankRows(names, scoreRows(projected, vectors, documents.length, size)).map((row) => Number(row.id))
  }

  function fuse(matched: number[], ranked: number[]) {
    const fused = new Float64Array(documents.length)
    for (const [i, id] of matched.entries()) fused[id] = 1 / (11 + i)
    for (const [i, id] of ranked.entries()) fused[id] = fused[id]! + 1 / (11 + i)
    // Only the sections BM25 matched change places, so sorting the tower's order takes few comparisons.
    return rank(ranked, fused)
  }

  function hybrid(query: string, matrix?: Float32Array) {
    return fuse(lexical(query), neural(query, matrix))
  }
  return {
    adapt,
    search(query: string, matrix?: Float32Array) {
      const scores = lexicalScores(query)
      const matched = rankMatches(scores)
      const ranked = neural(query, matrix)
      const seen = new Set(matched)
      return {
        lexical: matched,
        neural: ranked,
        hybrid: fuse(matched, ranked),
        // BM25 first, then the tower's order for the sections BM25 did not match.
        filled: [...matched, ...ranked.filter((id) => !seen.has(id))],
        // The BM25 score of the first result, 0 when nothing matched.
        best: matched.length > 0 ? scores[matched[0]!]! : 0,
      }
    },
    lexical,
    neural,
    hybrid,
    replace,
    append,
    get vectorBytes() {
      return vectors.byteLength
    },
  }
}
