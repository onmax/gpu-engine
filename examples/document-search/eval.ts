import { existsSync, globSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createIndex } from './search.ts'
import { headingRows, pickCut, readProbes, sectionText, signTest, splitSections } from './sets.ts'
import { dataFolder } from './tower.ts'

const words = Number(process.argv[2] ?? 12)
const runs = globSync('*.bin', { cwd: dataFolder })
  .toSorted()
  .map((file) => ({ name: file.replace('.bin', ''), bytes: readFileSync(join(dataFolder, file)) }))
const root = join(dataFolder, 'eval')
const sets = globSync('*/queries.jsonl', { cwd: root })
  .toSorted()
  .map((file) => file.split(/[/\\]/)[0]!)

// One record per query and run: whether each method put the right section first, and in the first five.
type Hits = Record<string, readonly [top1: boolean, top5: boolean]>
const records: { set: string; run: string; group: string; best: number; hits: Hits }[] = []
for (const set of sets) {
  const folder = join(root, set)
  const sections = globSync('docs/**/*.md', { cwd: folder })
    .toSorted()
    .flatMap((path) => splitSections(readFileSync(join(folder, path), 'utf8')))
  const fit = headingRows(sections)
  const { probes, excluded } = readProbes(
    readFileSync(join(folder, 'queries.jsonl'), 'utf8'),
    sections,
    new Set(fit.map((row) => row.input)),
  )
  const provenance = join(folder, 'provenance.json')
  if (existsSync(provenance)) console.log(JSON.parse(readFileSync(provenance, 'utf8')))
  console.log({ set, sections: sections.length, queries: probes.length, excluded, fitRows: fit.length })
  for (const { name, bytes } of runs) {
    const index = createIndex(
      sections.map((section) => sectionText(section, words)),
      bytes,
    )
    const map = index.adapt(fit)
    for (const { group, query, expected } of probes) {
      const plain = index.search(query)
      const adapted = index.search(query, map)
      const hit = (ranking: number[]) => [ranking[0] === expected, ranking.slice(0, 5).includes(expected)] as const
      records.push({
        set,
        run: name,
        group,
        best: plain.best,
        hits: {
          lexical: hit(plain.lexical),
          neural: hit(plain.neural),
          hybrid: hit(plain.hybrid),
          filled: hit(plain.filled),
          adapted: hit(adapted.neural),
          adaptedHybrid: hit(adapted.hybrid),
        },
      })
    }
  }
}

// The fused ranking only where BM25 is weak. Each set's cut is chosen on the other sets.
const cuts = Array.from({ length: 17 }, (_, i) => i)
for (const { name } of runs) {
  const chosen: Record<string, number> = {}
  for (const set of sets) {
    const others = records.filter((record) => record.run === name && record.set !== set)
    const cut = pickCut(
      others.map(({ best, hits }) => ({ best, lexical: hits['lexical']![0], fused: hits['hybrid']![0] })),
      cuts,
    )
    chosen[set] = cut
    for (const record of records) {
      if (record.run !== name || record.set !== set) continue
      record.hits = { ...record.hits, gated: record.hits[record.best <= cut ? 'hybrid' : 'lexical']! }
    }
  }
  console.log('cuts', name, chosen)
}

// Counts per run, and each method against BM25 on the same queries.
function report(label: string, subset: typeof records) {
  for (const { name } of runs) {
    const rows = subset.filter((record) => record.run === name)
    if (rows.length === 0) continue
    for (const method of Object.keys(rows[0]!.hits)) {
      const top1 = rows.filter((row) => row.hits[method]![0]).length
      const top5 = rows.filter((row) => row.hits[method]![1]).length
      const wins = rows.filter((row) => row.hits[method]![0] && !row.hits['lexical']![0]).length
      const losses = rows.filter((row) => !row.hits[method]![0] && row.hits['lexical']![0]).length
      const paired = method === 'lexical' ? {} : { wins, losses, p: Number(signTest(wins, losses).toFixed(4)) }
      console.log(label, name, method, { queries: rows.length, top1, top5, ...paired })
    }
  }
}
const groups = [...new Set(records.map((record) => record.group))]
for (const set of sets) {
  report(
    `${set} all`,
    records.filter((record) => record.set === set),
  )
}
for (const group of groups) {
  report(
    `every set ${group}`,
    records.filter((record) => record.group === group),
  )
}
report('every set all', records)
