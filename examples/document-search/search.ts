import { readFileSync } from 'node:fs'
import { scoreRows } from '../../src/heads/retrieve.ts'
import { retrieveTrain } from '../../src/heads/retrieve.train.ts'
import { featurize } from '../../src/kit/featurize.ts'
import { createForwardScratch, forward } from '../../src/kit/forward.ts'
import { plan } from '../../src/kit/plan.ts'
import { decode, dequantize } from '../../src/kit/weights.ts'
import { adamStep, createAdam } from '../../src/train/adam.ts'

export const frozen = readFileSync(new URL('../command-search/weights.bin', import.meta.url))

export function terms(text: string) {
  return text.toLowerCase().match(/[a-z]+/g) ?? []
}

/** Every word followed by the letter trigrams of the word between two edge marks. Shorter words stay whole. */
export function subwords(text: string) {
  const words = terms(text)
  const out: string[] = []
  for (let w = 0; w < words.length; w++) {
    const word = words[w]!
    out.push(word)
    if (word.length >= 3) {
      const marked = `\u00f8${word}\u00f8`
      const end = marked.length - 2
      for (let i = 0; i < end; i++) out.push(marked.slice(i, i + 3))
    }
  }
  return out.join(' ')
}

// Equal terms or one insertion, deletion or substitution for longer words.
function near(a: string, b: string) {
  if (a === b) return true
  if (Math.min(a.length, b.length) < 4 || Math.abs(a.length - b.length) > 1) return false
  let i = 0
  while (a[i] === b[i]) i++
  return a.slice(i + Number(a.length >= b.length)) === b.slice(i + Number(b.length >= a.length))
}

function addDeletes(map: Map<string, string[]>, word: string) {
  if (word.length < 4) return
  for (let i = 0; i < word.length; i++) {
    if (i > 0 && word.charCodeAt(i) === word.charCodeAt(i - 1)) continue
    const key = word.slice(0, i) + word.slice(i + 1)
    const bucket = map.get(key)
    if (bucket === undefined) map.set(key, [word])
    else bucket.push(word)
  }
}

function removeDeletes(map: Map<string, string[]>, word: string) {
  if (word.length < 4) return
  for (let i = 0; i < word.length; i++) {
    if (i > 0 && word.charCodeAt(i) === word.charCodeAt(i - 1)) continue
    const key = word.slice(0, i) + word.slice(i + 1)
    const bucket = map.get(key)
    if (bucket === undefined) continue
    const at = bucket.indexOf(word)
    if (at === -1) continue
    if (bucket.length === 1) {
      map.delete(key)
    } else {
      bucket[at] = bucket[bucket.length - 1]!
      bucket.pop()
    }
  }
}

const RADIX_THRESHOLD = 64
const RADIX_11 = 1 << 11
const RADIX_10 = 1 << 10
const radixC0 = new Uint32Array(RADIX_11)
const radixC1 = new Uint32Array(RADIX_11)
const radixC2 = new Uint32Array(RADIX_10)
let radixKeys = new Uint32Array(0)
let radixIdxA = new Uint32Array(0)
let radixIdxB = new Uint32Array(0)

function prefixSums(counts: Uint32Array, total: number): boolean {
  let sum = 0
  for (let i = 0; i < counts.length; i++) {
    const c = counts[i]!
    if (c === total) return true
    counts[i] = sum
    sum += c
  }
  return false
}

/** Descending document indices for `scores[0..n-1]`, lower index first on a tie (including -0 and +0). */
function rankFloat32Indices(scores: Float32Array, n: number): number[] | undefined {
  if (radixKeys.length < n) {
    radixKeys = new Uint32Array(n)
    radixIdxA = new Uint32Array(n)
    radixIdxB = new Uint32Array(n)
  }
  const bits = new Uint32Array(scores.buffer, scores.byteOffset, n)
  const keys = radixKeys
  radixC0.fill(0)
  radixC1.fill(0)
  radixC2.fill(0)
  for (let i = 0; i < n; i++) {
    const b = bits[i]!
    if ((b & 0x7fffffff) > 0x7f800000) return undefined
    // Map IEEE-754 float32 bits to unsigned descending order, normalizing -0 to +0 so ties match JS subtraction.
    const key = (b & 0x80000000) !== 0 ? (b === 0x80000000 ? 0x7fffffff : b) : (b ^ 0x7fffffff) >>> 0
    keys[i] = key
    radixC0[key & 0x7ff] = radixC0[key & 0x7ff]! + 1
    radixC1[(key >>> 11) & 0x7ff] = radixC1[(key >>> 11) & 0x7ff]! + 1
    radixC2[key >>> 22] = radixC2[key >>> 22]! + 1
  }
  let src = radixIdxA
  let dst = radixIdxB
  let initialized = false
  if (!prefixSums(radixC0, n)) {
    for (let i = 0; i < n; i++) {
      const b = keys[i]! & 0x7ff
      const pos = radixC0[b]!
      radixC0[b] = pos + 1
      src[pos] = i
    }
    initialized = true
  }
  if (!prefixSums(radixC1, n)) {
    if (initialized) {
      for (let i = 0; i < n; i++) {
        const idx = src[i]!
        const b = (keys[idx]! >>> 11) & 0x7ff
        const pos = radixC1[b]!
        radixC1[b] = pos + 1
        dst[pos] = idx
      }
      const swap = src
      src = dst
      dst = swap
    } else {
      for (let i = 0; i < n; i++) {
        const b = (keys[i]! >>> 11) & 0x7ff
        const pos = radixC1[b]!
        radixC1[b] = pos + 1
        src[pos] = i
      }
      initialized = true
    }
  }
  if (!prefixSums(radixC2, n)) {
    if (initialized) {
      for (let i = 0; i < n; i++) {
        const idx = src[i]!
        const b = keys[idx]! >>> 22
        const pos = radixC2[b]!
        radixC2[b] = pos + 1
        dst[pos] = idx
      }
      src = dst
    } else {
      for (let i = 0; i < n; i++) {
        const b = keys[i]! >>> 22
        const pos = radixC2[b]!
        radixC2[b] = pos + 1
        src[pos] = i
      }
      initialized = true
    }
  }
  const out: number[] = []
  out.length = n
  if (initialized) {
    for (let i = 0; i < n; i++) out[i] = src[i]!
  } else {
    for (let i = 0; i < n; i++) out[i] = i
  }
  return out
}

function rankIndices(scores: Float32Array, n: number): number[] {
  if (n >= RADIX_THRESHOLD) {
    const ranked = rankFloat32Indices(scores, n)
    if (ranked !== undefined) return ranked
  }
  const out: number[] = []
  out.length = n
  for (let i = 0; i < n; i++) out[i] = i
  out.sort((a, b) => scores[b]! - scores[a]!)
  return out
}

export function createIndex(texts: string[], bytes: Uint8Array) {
  const file = decode(bytes)
  const model = plan(file.definition)
  const weights = dequantize(file, model)
  // A tower trained on subwords reads every text and query the same way.
  const pieces = file.definition.name.endsWith('subwords') ? subwords : (text: string) => text
  const size = model.outWidth
  const rowsBuf = new Int32Array(model.maxTokens * model.slots)
  const scratch = createForwardScratch(model)
  function encode(text: string): Float32Array {
    const { rows, count } = featurize(model.definition.input, pieces(text), rowsBuf)
    return forward(model, weights, rows, count, undefined, undefined, scratch).subarray(0, size)
  }
  let vectors = new Float32Array(texts.length * size)
  const postings = new Map<string, Map<number, number>>()
  // Built lazily on the first lexical lookup of a 4+ letter term so neural-only builds pay nothing.
  let deletes: Map<string, string[]> | undefined
  const matchSet = new Set<string>()
  const documents: string[][] = []
  let total = 0

  let lexScores = new Float64Array(0)
  let neuralScores = new Float32Array(0)
  const neuralProj = new Float32Array(size)
  let matchedFlags = new Uint8Array(0)
  let fusedScores = new Float64Array(0)

  function ensureDeletes(): Map<string, string[]> {
    if (deletes === undefined) {
      deletes = new Map()
      for (const word of postings.keys()) addDeletes(deletes, word)
    }
    return deletes
  }

  function replace(id: number, text: string) {
    const before = documents[id] ?? []
    for (const word of before) {
      const hits = postings.get(word)
      hits?.delete(id)
      if (hits?.size === 0) {
        postings.delete(word)
        if (deletes !== undefined) removeDeletes(deletes, word)
      }
    }
    const words = terms(text)
    documents[id] = words
    total += words.length - before.length
    for (const word of words) {
      let hits = postings.get(word)
      if (hits === undefined) {
        hits = new Map<number, number>()
        postings.set(word, hits)
        if (deletes !== undefined) addDeletes(deletes, word)
      }
      hits.set(id, (hits.get(id) ?? 0) + 1)
    }
    vectors.set(encode(words.join(' ')), id * size)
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

  function nearTerms(term: string): string[] {
    if (term.length < 4) return postings.has(term) ? [term] : []
    const index = ensureDeletes()
    matchSet.clear()
    if (postings.has(term)) matchSet.add(term)
    const longer = index.get(term)
    if (longer !== undefined) {
      for (let j = 0; j < longer.length; j++) {
        const word = longer[j]!
        if (near(word, term)) matchSet.add(word)
      }
    }
    const allowShorter = term.length >= 5
    for (let i = 0; i < term.length; i++) {
      if (i > 0 && term.charCodeAt(i) === term.charCodeAt(i - 1)) continue
      const key = term.slice(0, i) + term.slice(i + 1)
      if (allowShorter && postings.has(key)) matchSet.add(key)
      const bucket = index.get(key)
      if (bucket !== undefined) {
        for (let j = 0; j < bucket.length; j++) {
          const word = bucket[j]!
          if (word !== term && near(word, term)) matchSet.add(word)
        }
      }
    }
    if (matchSet.size === 0) return []
    const matches = Array.from(matchSet)
    matchSet.clear()
    if (matches.length > 1) matches.sort()
    return matches
  }

  function lexicalQuery(query: string): { matched: number[]; best: number } {
    const n = documents.length
    if (lexScores.length < n) lexScores = new Float64Array(n)
    const scores = lexScores
    const matched: number[] = []
    const words = terms(query)
    for (let w = 0; w < words.length; w++) {
      const term = words[w]!
      // Keep floating-point addition order independent of the edit history.
      const matches = nearTerms(term)
      for (let m = 0; m < matches.length; m++) {
        const word = matches[m]!
        const hits = postings.get(word)!
        const idf = Math.log(1 + (n - hits.size + 0.5) / (hits.size + 0.5))
        const weight = (word === term ? 1 : 0.5) * idf
        for (const [id, tf] of hits) {
          const length = (documents[id]!.length * n) / total
          const delta = (weight * tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * length))
          const prev = scores[id]!
          if (prev === 0 && delta > 0) matched.push(id)
          scores[id] = prev + delta
        }
      }
    }
    if (matched.length === 0) return { matched, best: 0 }
    if (matched.length > 1) matched.sort((a, b) => scores[b]! - scores[a]! || a - b)
    const best = scores[matched[0]!]!
    for (let i = 0; i < matched.length; i++) scores[matched[i]!] = 0
    return { matched, best }
  }

  function lexical(query: string) {
    return lexicalQuery(query).matched
  }

  function adapt(examples: { input: string; gold: string[] }[]) {
    const n = documents.length
    const matrix = Float32Array.from({ length: size * size }, (_, i) => Number(i % (size + 1) === 0))
    const optimizer = createAdam(matrix.length)
    const pairs = examples.map(({ input, gold }) => ({
      query: encode(input).slice(),
      ids: Int32Array.from(gold.map(Number)),
    }))
    const projBuf = new Float32Array(size)
    const scoresBuf = new Float32Array(n)
    const dQueryAcc = new Float64Array(size)
    const dQuery = new Float32Array(size)
    const dMatrix = new Float32Array(size * size)
    let step = 0
    for (let epoch = 0; epoch < 10; epoch++) {
      for (const { query, ids } of pairs) {
        scoreRows(query, matrix, size, size, projBuf)
        scoreRows(projBuf, vectors, n, size, scoresBuf)
        const { dLogits } = retrieveTrain.loss({ kind: 'retrieve', size }, scoresBuf, ids, 1)
        dQueryAcc.fill(0)
        for (let r = 0; r < n; r++) {
          const d = dLogits[r]!
          const base = r * size
          for (let i = 0; i < size; i++) dQueryAcc[i] = dQueryAcc[i]! + d * vectors[base + i]!
        }
        for (let i = 0; i < size; i++) dQuery[i] = dQueryAcc[i]!
        for (let r = 0; r < size; r++) {
          const d = dQuery[r]!
          const base = r * size
          for (let i = 0; i < size; i++) dMatrix[base + i] = d * query[i]!
        }
        adamStep(optimizer, matrix, dMatrix, ++step, 0.001)
      }
    }
    return matrix
  }

  function neural(query: string, matrix?: Float32Array) {
    const n = documents.length
    if (neuralScores.length < n) neuralScores = new Float32Array(n)
    const raw = encode(terms(query).join(' '))
    const projected = matrix ? scoreRows(raw, matrix, size, size, neuralProj) : raw
    const scores = scoreRows(projected, vectors, n, size, neuralScores)
    return rankIndices(scores, n)
  }

  function fuse(matched: number[], ranked: number[], withFilled: true): { hybrid: number[]; filled: number[] }
  function fuse(matched: number[], ranked: number[], withFilled?: false): { hybrid: number[] }
  function fuse(matched: number[], ranked: number[], withFilled = false) {
    const m = matched.length
    if (m === 0) {
      return withFilled ? { hybrid: ranked.slice(), filled: ranked.slice() } : { hybrid: ranked.slice() }
    }
    const n = documents.length
    if (matchedFlags.length < n) {
      matchedFlags = new Uint8Array(n)
      fusedScores = new Float64Array(n)
    }
    for (let i = 0; i < m; i++) {
      const id = matched[i]!
      matchedFlags[id] = 1
      fusedScores[id] = 1 / (11 + i)
    }
    let filled: number[] | undefined
    let fi = 0
    if (withFilled) {
      filled = []
      filled.length = n
      for (let i = 0; i < m; i++) filled[fi++] = matched[i]!
    }
    for (let r = 0; r < n; r++) {
      const id = ranked[r]!
      if (matchedFlags[id] === 1) {
        fusedScores[id] = fusedScores[id]! + 1 / (11 + r)
      } else if (filled !== undefined) {
        filled[fi++] = id
      }
    }
    // Only the matched sections change places relative to the tower's descending order, so sort matched and merge.
    const sortedMatched = matched.toSorted((a, b) => fusedScores[b]! - fusedScores[a]! || a - b)
    const merged: number[] = []
    merged.length = n
    let mi = 0
    let oi = 0
    for (let r = 0; r < n; r++) {
      const uid = ranked[r]!
      if (matchedFlags[uid] === 1) continue
      const uScore = 1 / (11 + r)
      while (mi < m) {
        const mid = sortedMatched[mi]!
        const mScore = fusedScores[mid]!
        if (mScore > uScore || (mScore === uScore && mid < uid)) {
          merged[oi++] = mid
          mi++
        } else {
          break
        }
      }
      merged[oi++] = uid
    }
    while (mi < m) merged[oi++] = sortedMatched[mi++]!
    for (let i = 0; i < m; i++) matchedFlags[matched[i]!] = 0
    return filled === undefined ? { hybrid: merged } : { hybrid: merged, filled }
  }

  function hybrid(query: string, matrix?: Float32Array) {
    return fuse(lexical(query), neural(query, matrix)).hybrid
  }
  return {
    adapt,
    search(query: string, matrix?: Float32Array) {
      const { matched, best } = lexicalQuery(query)
      const ranked = neural(query, matrix)
      const { hybrid: fused, filled } = fuse(matched, ranked, true)
      return {
        lexical: matched,
        neural: ranked,
        hybrid: fused,
        // BM25 first, then the tower's order for the sections BM25 did not match.
        filled,
        // The BM25 score of the first result, 0 when nothing matched.
        best,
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
