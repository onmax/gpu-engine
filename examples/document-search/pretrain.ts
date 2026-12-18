// Trains the document tower on the public pairs of corpus.ts: node examples/document-search/pretrain.ts
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { groupPairs, parsePairs, withoutDev } from './corpus.ts'
import definition from './document-search.model.ts'
import subwordDefinition from './document-subwords.model.ts'
import { createIndex, subwords } from './search.ts'
import { dataFolder, fitTower, type Split, type Teacher } from './tower.ts'

/** Top 1 and top 5 hits of both rankings over the candidates of one split. */
function hits({ table, rows }: ReturnType<typeof groupPairs>, bytes: Uint8Array) {
  const index = createIndex(
    table.map((row) => row.text),
    bytes,
  )
  const within = (k: number, rank: (query: string) => number[]) =>
    rows.filter(({ input, gold }) =>
      rank(input)
        .slice(0, k)
        .some((id) => gold.includes(String(id))),
    ).length
  return {
    queries: rows.length,
    candidates: table.length,
    neural: { top1: within(1, index.neural), top5: within(5, index.neural) },
    lexical: { top1: within(1, index.lexical), top5: within(5, index.lexical) },
    hybrid: { top1: within(1, index.hybrid), top5: within(5, index.hybrid) },
  }
}

function floats(name: string) {
  return new Float32Array(Uint8Array.from(readFileSync(join(dataFolder, name))).buffer)
}

function teacherVectors(train: Split): Teacher {
  const { size } = JSON.parse(readFileSync(join(dataFolder, 'teacher.json'), 'utf8'))
  // A smaller run uses a prefix of the pairs, so its rows are a prefix of the teacher's.
  const teacher = { size, queries: floats('teacher-queries.f32'), texts: floats('teacher-texts.f32') }
  if (teacher.queries.length < train.rows.length * size || teacher.texts.length < train.table.length * size)
    throw new Error('the teacher vectors cover fewer rows than the training pairs')
  return teacher
}

const { values } = parseArgs({
  options: {
    seed: { type: 'string', default: '1' },
    pairs: { type: 'string', default: '100000' },
    epochs: { type: 'string', default: '15' },
    rate: { type: 'string', default: '0.01' },
    dropout: { type: 'string', default: '0.3' },
    teacher: { type: 'boolean', default: false },
    subwords: { type: 'boolean', default: false },
  },
})
if (!existsSync(join(dataFolder, 'corpus-ready'))) throw new Error(`no corpus-ready file in ${dataFolder}`)
const read = (name: string) => parsePairs(readFileSync(join(dataFolder, name), 'utf8'))
const devPairs = read('dev.jsonl')
const trainPairs = withoutDev(read('train.jsonl'), devPairs).slice(0, Number(values.pairs))
const train = groupPairs(trainPairs)
const dev = groupPairs(devPairs)
const seed = Number(values.seed)
const recipe = {
  seed,
  epochs: Number(values.epochs),
  batch: 256,
  learningRate: Number(values.rate),
  wordDropout: Number(values.dropout),
}
// The subword tower trains on the same pairs, each text written out as words and trigrams.
const pieces = ({ table, rows }: ReturnType<typeof groupPairs>) => ({
  table: table.map((row) => ({ ...row, text: subwords(row.text) })),
  rows: rows.map((row) => ({ ...row, input: subwords(row.input) })),
})
const [model, fitTrain, fitDev] = values.subwords
  ? [subwordDefinition, pieces(train), pieces(dev)]
  : [definition, train, dev]
const run = fitTower(model, fitTrain, fitDev, {
  ...recipe,
  teacher: values.teacher ? teacherVectors(train) : undefined,
  onEpoch: console.log,
})
const report = {
  name: `${values.subwords ? 'subwords-' : ''}${values.teacher ? 'teacher' : 'public'}-${trainPairs.length}-e${values.epochs}-r${values.rate}-seed${seed}`,
  ...recipe,
  pairs: trainPairs.length,
  queries: train.rows.length,
  passages: train.table.length,
  bestEpoch: run.epoch,
  devRank: run.devRank,
  seconds: run.seconds,
  bytes: run.bytes.byteLength,
  dev: hits(dev, run.bytes),
}
writeFileSync(join(dataFolder, `${report.name}.bin`), run.bytes)
writeFileSync(join(dataFolder, `${report.name}.json`), JSON.stringify(report, null, 2))
console.log(report)
