import { globSync, readFileSync } from 'node:fs'
import { cpus } from 'node:os'
import { join } from 'node:path'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { train, type TrainData } from '../../src/train/trainer.ts'
import definition from '../command-search/command-search.model.ts'
import { createIndex, frozen, terms } from './search.ts'
import { headingRows, sectionText, splitSections } from './sets.ts'
import { sharedData } from './shared.ts'
import { dataFolder } from './tower.ts'

// One intended destination per query. Never passed to the trainer.
const probes = [
  ['Concurrent runs and destroy', 'concurrent runs', 'destoy model', 'release resources after requests'],
  ['The weights file', 'weights file format', 'wieghts file', 'where are parameters stored'],
  ['Backend selection and availability', 'backend availability', 'backnd selection', 'can this machine use the gpu'],
  ['Quantization aware training', 'quantization training', 'quantizaton aware', 'how to learn with fewer bits'],
  ['The tries log', 'tries history', 'treis log', 'record of previous attempts'],
  ['Retrieve table', 'retrieve rows', 'retrive table', 'list of candidate answers'],
  ['JSONL row format', 'jsonl input', 'jsonl row formt', 'what goes on each line'],
  ['The sealed test set invariants', 'sealed set', 'seald test', 'prevent looking at final answers'],
  ['Browser support', 'supported browsers', 'brower support', 'will it run in safari'],
  ['The TypeScript trainer', 'typescript training', 'typescrit trainer', 'learn parameters without python'],
  ['Inspecting op costs with plan', 'op costs', 'inspectng costs', 'how expensive is each layer'],
  ['Locking and changing data', 'changing datasets', 'locking datta', 'can i edit the examples'],
] as const

const sections = globSync('docs/content/docs/**/*.md')
  .toSorted()
  .flatMap((path) => splitSections(readFileSync(path, 'utf8')))
  .map((section) => ({ ...section, text: sectionText(section, 12), longText: sectionText(section, 32) }))
const table = sections.map(({ text }, i) => ({ id: String(i), text }))
const data = {
  table,
  train: headingRows(sections),
  dev: sections.map(({ words }, i) => ({ input: words.slice(0, 6).join(' '), gold: [String(i)] })),
}
const seed = Number(process.argv[2] ?? 1)
async function fit(corpus: TrainData) {
  const started = performance.now()
  const result = await train(definition, corpus, {
    seeds: [seed],
    epochs: 20,
    batch: 8,
    learningRate: 0.02,
    warmup: 0.1,
    budgetSeconds: 60,
    negatives: 8,
  })
  const bytes = encode(toWeightsFile(result.plan, result.weights))
  const run = result.runs[0]!
  return {
    bytes,
    trainMs: performance.now() - started,
    stop: result.stoppedBy,
    epoch: run.best.epoch,
    last: encode(toWeightsFile(result.plan, run.last.weights)),
  }
}
const { bytes: local, trainMs, stop } = await fit(data)
const shared = await fit(sharedData)
function sourceHits(bytes: Uint8Array) {
  const source = createIndex(
    sharedData.table.map((row) => row.text),
    bytes,
  )
  const hits = (rows: { input: string; gold: string[] }[]) =>
    rows.filter((row) => String(source.neural(row.input)[0]) === row.gold[0]).length
  return { train: hits(sharedData.train), dev: hits(sharedData.dev) }
}
const sourceWords = new Set([
  ...sharedData.table.flatMap((row) => terms(row.text)),
  ...sharedData.train.flatMap((row) => terms(row.input)),
])
const probeWords = new Set(probes.flatMap(([, ...queries]) => queries.flatMap(terms)))
const texts = table.map((row) => row.text)
const globalIndex = createIndex(texts, shared.bytes)
const startAdapt = performance.now()
const matrix = globalIndex.adapt(data.train)
const adaptMs = performance.now() - startAdapt

console.log({
  cpu: cpus()[0]?.model,
  node: process.version,
  sections: table.length,
  trainingRows: data.train.length,
  seed,
  trainMs,
  stop,
  sharedTrainMs: shared.trainMs,
  sharedStop: shared.stop,
  sharedBytes: shared.bytes.byteLength,
  sourceSections: sharedData.table.length,
  sourceEpoch: shared.epoch,
  sourceTrainRows: sharedData.train.length,
  sourceTop1: sourceHits(shared.bytes),
  sourceLastTop1: sourceHits(shared.last),
  probeWords: probeWords.size,
  seenWords: [...probeWords].filter((word) => sourceWords.has(word)).length,
  adaptMs,
  mapBytes: matrix.byteLength,
  modelBytes: local.byteLength,
})

// Finished runs of pretrain.ts, each with the query map fitted on both section lengths.
const publicRuns = globSync('*.bin', { cwd: dataFolder })
  .toSorted()
  .map((file) => {
    const name = file.replace('.bin', '')
    const bytes = readFileSync(join(dataFolder, file))
    console.log(JSON.parse(readFileSync(join(dataFolder, `${name}.json`), 'utf8')))
    const indexes = [texts, sections.map((section) => section.longText)].map((rows) => {
      const index = createIndex(rows, bytes)
      const start = performance.now()
      const map = index.adapt(data.train)
      return { index, map, adaptMs: performance.now() - start }
    })
    console.log({
      name,
      adaptMs: indexes.map((entry) => entry.adaptMs),
      mapBytes: indexes[0]!.map.byteLength,
    })
    return { name, bytes, indexes }
  })
function publicRanks(query: string) {
  return Object.fromEntries(
    publicRuns.flatMap(({ name, indexes }) =>
      indexes.flatMap(({ index, map }, i) => {
        const method = `${name} ${i === 0 ? 12 : 32} words`
        const plain = index.search(query)
        const adapted = index.search(query, map)
        return [
          ...(i === 0 ? [] : [['lexical 32 words', plain.lexical] as const]),
          [method, plain.neural] as const,
          [`${method} hybrid`, plain.hybrid] as const,
          [`${method} adapted`, adapted.neural] as const,
          [`${method} adapted hybrid`, adapted.hybrid] as const,
        ]
      }),
    ),
  )
}

const baseline = createIndex(texts, frozen)
const project = createIndex(texts, local)
const records = probes.flatMap(([heading, ...queries]) => {
  const ids = sections.flatMap(({ title }, i) => (title.join(' ') === heading.toLowerCase() ? [i] : []))
  if (ids.length !== 1) throw new Error(heading)
  return queries.map((query, i) => {
    if ([...data.train, ...data.dev, ...sharedData.train, ...sharedData.dev].some((row) => row.input === query))
      throw new Error(query)
    const { lexical, neural, hybrid } = project.search(query)
    const ranks = Object.entries({
      lexical,
      transfer: baseline.neural(query),
      neural,
      hybrid,
      global: globalIndex.neural(query),
      globalHybrid: globalIndex.hybrid(query),
      adapted: globalIndex.neural(query, matrix),
      adaptedHybrid: globalIndex.hybrid(query, matrix),
      ...publicRanks(query),
    })
    return { group: ['keywords', 'typos', 'phrases'][i], query, ranks: new Map(ranks), expected: ids[0]! }
  })
})
for (const group of ['keywords', 'typos', 'phrases', 'all']) {
  const subset = records.filter((record) => group === 'all' || record.group === group)
  for (const method of subset[0]!.ranks.keys()) {
    const hits = (k: number) => subset.filter((row) => row.ranks.get(method)!.slice(0, k).includes(row.expected)).length
    console.log(group, method, { top1: hits(1), top5: hits(5), queries: subset.length })
  }
}

function measure(run: (i: number) => void, capacity?: () => number) {
  for (let i = 0; i < 10; i++) run(i)
  const times: number[] = []
  for (let i = 10; times.length < 100; i++) {
    const before = capacity?.()
    const start = performance.now()
    run(i)
    const elapsed = performance.now() - start
    if (before === capacity?.()) times.push(elapsed)
  }
  times.sort((a, b) => a - b)
  return { medianMs: times[49], p95Ms: times[94] }
}
for (const count of [texts.length, 5000]) {
  const rows = Array.from({ length: count }, (_, i) => texts[i % texts.length]!)
  const start = performance.now()
  const index = createIndex(rows, local)
  const buildMs = performance.now() - start
  const frozenIndex = createIndex(rows, frozen)
  const sharedIndex = createIndex(rows, shared.bytes)
  const query = (i: number) => records[i % records.length]!.query
  const lexical = measure((i) => index.lexical(query(i)))
  const transfer = measure((i) => frozenIndex.neural(query(i)))
  const neural = measure((i) => index.neural(query(i)))
  const hybrid = measure((i) => index.hybrid(query(i)))
  const global = measure((i) => sharedIndex.neural(query(i)))
  const globalHybrid = measure((i) => sharedIndex.hybrid(query(i)))
  const adapted = measure((i) => sharedIndex.neural(query(i), matrix))
  const adaptedHybrid = measure((i) => sharedIndex.hybrid(query(i), matrix))
  const replace = measure((i) => index.replace(0, texts[i % texts.length]!))
  const vectorBytes = index.vectorBytes
  const growth = performance.now()
  index.append(texts[0]!)
  console.log({
    count,
    buildMs,
    vectorBytes,
    lexical,
    transfer,
    neural,
    hybrid,
    global,
    globalHybrid,
    adapted,
    adaptedHybrid,
    replace,
    growAndAppendMs: performance.now() - growth,
    append: measure(
      (i) => index.append(texts[i % texts.length]!),
      () => index.vectorBytes,
    ),
  })
}

const [run] = publicRuns
if (run) {
  const { map } = run.indexes[0]!
  for (const count of [texts.length, 5000]) {
    const rows = Array.from({ length: count }, (_, i) => texts[i % texts.length]!)
    const start = performance.now()
    const index = createIndex(rows, run.bytes)
    const buildMs = performance.now() - start
    const query = (i: number) => records[i % records.length]!.query
    console.log({
      name: run.name,
      count,
      buildMs,
      vectorBytes: index.vectorBytes,
      neural: measure((i) => index.neural(query(i))),
      hybrid: measure((i) => index.hybrid(query(i))),
      adapted: measure((i) => index.neural(query(i), map)),
      adaptedHybrid: measure((i) => index.hybrid(query(i), map)),
      replace: measure((i) => index.replace(0, texts[i % texts.length]!)),
      append: measure(
        (i) => index.append(texts[i % texts.length]!),
        () => index.vectorBytes,
      ),
    })
  }
}
