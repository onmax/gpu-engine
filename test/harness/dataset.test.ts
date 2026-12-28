import { createHash } from 'node:crypto'
import { appendFile, cp, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import {
  checkData,
  checkShared,
  type DataFacts,
  generateData,
  generatedFile,
  LOCK_FILE,
  lockText,
  parseLock,
  runDataStep,
  setSeed,
} from '../../src/harness/dataset.ts'
import { listSetFiles, parseRow, writeDataFile } from '../../src/harness/io.ts'
import { loadProject } from '../../src/harness/project.ts'
import type { CommandContext, DatasetGenerator, Diagnostic, Project, SetKind } from '../../src/types.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const poison = join(fixture, 'poison')
const temps: string[] = []

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-dataset-'))
  temps.push(dir)
  return dir
}

/** A copy of a fixture package, so reads.jsonl, planted rows and lock edits never touch the committed fixture. */
async function copyFixture(source = fixture, options: { lock?: boolean } = {}): Promise<Project> {
  const dir = await tempDir()
  // The poison fixture re-exports its parent's files, so copy the parent and point at the child.
  await cp(fixture, dir, { recursive: true })
  const project = await loadProject(join(dir, relative(fixture, source)))
  if (options.lock === false) await rm(join(project.dir, LOCK_FILE))
  return project
}

const context: CommandContext = {
  command: 'loop',
  dir: '.',
  positionals: [],
  flags: {},
  print: () => {},
  printError: () => {},
}

function withCode(found: readonly Diagnostic[], code: Diagnostic['code']): Diagnostic[] {
  return found.filter((entry) => entry.code === code)
}

/** Asserts that no diagnostic contains any of `texts`, ignoring case. */
function expectNoExampleText(found: readonly Diagnostic[], texts: readonly string[]): void {
  const serialized = JSON.stringify(found).toLowerCase()
  for (const text of texts) expect(serialized).not.toContain(text.toLowerCase())
}

async function append(project: Project, file: string, ...rows: readonly (string | object)[]): Promise<void> {
  const lines = rows.map((row) => (typeof row === 'string' ? row : JSON.stringify(row)))
  await appendFile(join(project.dir, file), `${lines.join('\n')}\n`)
}

async function readText(project: Project, file: string): Promise<string> {
  return readFile(join(project.dir, file), 'utf8')
}

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('the committed fixtures pass every data check', () => {
  it('passes on the fixture with its lock', async () => {
    expect(await checkData(context, await copyFixture())).toEqual([])
  })

  it('passes on the poison fixture, whose test files are not JSON, using the fingerprints in its lock', async () => {
    expect(await checkData(context, await copyFixture(poison))).toEqual([])
  })

  it('records the committed lock when the fixture has none', async () => {
    const project = await copyFixture(fixture, { lock: false })
    const step = await runDataStep(context, project)
    expect(step.diagnostics).toEqual([])
    expect(step.written).toEqual([])
    const committed = parseLock(await readFile(join(fixture, LOCK_FILE), 'utf8'))
    expect(parseLock(await readText(project, LOCK_FILE))).toEqual(committed)
    expect(step.lock).toEqual(committed)
    expect(Object.keys(step.examples.train)).toEqual(['main'])
    expect(step.examples.dev.main).toHaveLength(16)
  })

  it('keeps the poison lock equal to the fixture lock with the poison file hash', async () => {
    const parent = parseLock(await readFile(join(fixture, LOCK_FILE), 'utf8'))
    const child = parseLock(await readFile(join(poison, LOCK_FILE), 'utf8'))
    const bytes = await readFile(join(poison, 'data/test/main.jsonl'))
    const sha256 = createHash('sha256').update(bytes).digest('hex')
    expect(parent?.test?.fingerprints?.inputs).toHaveLength(16)
    expect(child).toEqual({
      ...parent,
      test: { ...parent?.test, files: { 'data/test/main.jsonl': { sha256, examples: 16 } } },
    })
  })
})

describe('DATA_SET_MISSING', () => {
  it.each(['train', 'dev', 'test'] as const)(
    'reports a %s set with no file, with its pattern and count',
    async (kind) => {
      const project = await copyFixture(fixture, { lock: false })
      await rm(join(project.dir, `data/${kind}/main.jsonl`))
      const found = withCode(await checkData(context, project), 'DATA_SET_MISSING')
      expect(found.map((entry) => entry.message)).toEqual([
        `0 files match data/${kind}/*.jsonl, so the ${kind} set is missing`,
      ])
    },
  )
})

describe('DATA_SET_TOO_SMALL', () => {
  it('reports a file with fewer rows than minSize, with the file and both counts', async () => {
    const project = await copyFixture(fixture, { lock: false })
    const rows = (await readText(project, 'data/dev/main.jsonl')).split('\n').slice(0, 10)
    await writeFile(join(project.dir, 'data/dev/main.jsonl'), `${rows.join('\n')}\n`)
    const found = await checkData(context, project)
    expect(found).toEqual([
      expect.objectContaining({
        code: 'DATA_SET_TOO_SMALL',
        file: 'data/dev/main.jsonl',
        message: 'data/dev/main.jsonl has 10 examples; minSize.dev is 12',
      }),
    ])
    expectNoExampleText(found, ['Ingrid', 'planted', 'garden', 'dev-garden'])
  })
})

describe('DATA_ROW_INVALID', () => {
  it('counts rows that do not parse or do not fit the tag head, with the file and first line', async () => {
    const project = await copyFixture(fixture, { lock: false })
    await append(
      project,
      'data/dev/main.jsonl',
      'canaryzeta is not json {',
      { input: 'Canaryzeta waited 3 minutes', gold: ['name', 'other'], group: 'dev-bus' },
      { input: 'Canaryzeta waited', gold: 'name', group: 'dev-bus' },
      { input: { text: 'canaryzeta waited', flags: { loud: [true, false] } }, gold: ['other', 'other'] },
      { input: 'Canaryzeta waited', gold: ['name', 'other'], group: 'dev-bus', vocab: 'Canaryzeta' },
      { input: 'Canaryzeta waited', gold: ['name', 'other'], group: 'dev-bus', vocab: ['Canaryzeta', 3] },
    )
    const found = await checkData(context, project)
    expect(found).toEqual([
      expect.objectContaining({
        code: 'DATA_ROW_INVALID',
        file: 'data/dev/main.jsonl',
        line: 17,
        message:
          'data/dev/main.jsonl: 6 rows are not a JSON { input, gold } row with gold in the shape of the head (first at line 17)',
      }),
    ])
    expectNoExampleText(found, ['canaryzeta', 'waited', 'loud'])
  })

  it('counts test rows the digest cannot decode, without the rows', async () => {
    const project = await copyFixture(fixture, { lock: false })
    await append(project, 'data/test/main.jsonl', 'canaryzeta sealed row {')
    const found = await checkData(context, project)
    expect(found).toEqual([
      expect.objectContaining({
        code: 'DATA_ROW_INVALID',
        file: 'data/test/main.jsonl',
        message: "data/test/main.jsonl: 1 row is not a JSON { input, gold } row (counted by the guard's digest)",
      }),
    ])
    expectNoExampleText(found, ['canaryzeta', 'sealed row'])
  })
})

describe('DATA_LABEL_UNKNOWN', () => {
  it('counts rows with a gold label outside the head, with the file and first line', async () => {
    const project = await copyFixture(fixture, { lock: false })
    await append(project, 'data/dev/main.jsonl', {
      input: 'Canaryzeta planted 3 trees',
      gold: ['name', 'other', 'number', 'canarylabel'],
      group: 'dev-garden',
    })
    const found = await checkData(context, project)
    expect(found).toEqual([
      expect.objectContaining({
        code: 'DATA_LABEL_UNKNOWN',
        file: 'data/dev/main.jsonl',
        line: 17,
        message: 'data/dev/main.jsonl: 1 row has a gold label outside the head labels (first at line 17)',
      }),
    ])
    expectNoExampleText(found, ['canaryzeta', 'canarylabel', 'planted'])
  })
})

describe('DATA_SPLIT_OVERLAP', () => {
  it('finds a train example in dev after normalising case and whitespace', async () => {
    const project = await copyFixture(fixture, { lock: false })
    const gold = ['name', 'other', 'number', 'other', 'other', 'other', 'other']
    await append(project, 'data/dev/main.jsonl', {
      input: '  ALICE   moved 2\tboxes to THE shelf ',
      gold,
      group: 'dev-garden',
    })
    const found = await checkData(context, project)
    expect(withCode(found, 'DATA_SPLIT_OVERLAP').map((entry) => entry.message)).toEqual([
      '1 example appears in both train (data/train/main.jsonl) and dev (data/dev/main.jsonl)',
    ])
    expectNoExampleText(found, ['alice', 'moved', 'boxes', 'shelf'])
  })

  it('finds a variant of a test example in train through the test fingerprints', async () => {
    const project = await copyFixture(fixture, { lock: false })
    const gold = ['other', 'other', 'number', 'other', 'other', 'other', 'other']
    await append(
      project,
      'data/train/main.jsonl',
      { input: 'marta BAKED 2   loaves in the kitchen', gold, group: 'train-shelf' },
      { input: 'NIKOLAI baked 16 loaves in the kitchen\t', gold, group: 'train-shelf' },
    )
    const found = await checkData(context, project)
    expect(withCode(found, 'DATA_SPLIT_OVERLAP').map((entry) => entry.message)).toEqual([
      '2 examples appear in both train (data/train/main.jsonl) and test (data/test/main.jsonl)',
    ])
    expectNoExampleText(found, ['marta', 'nikolai', 'baked', 'loaves', 'kitchen'])
  })
})

describe('DATA_GROUP_SHARED', () => {
  it('reports a group in train and dev, and a test group in train, without the group names', async () => {
    const project = await copyFixture(fixture, { lock: false })
    const gold = ['name', 'other', 'number', 'other', 'other']
    await append(project, 'data/dev/main.jsonl', {
      input: 'Lucia counted 5 canaryzeta birds',
      gold,
      group: 'canary-shared-group',
    })
    await append(
      project,
      'data/train/main.jsonl',
      { input: 'Alice counted 7 canaryzeta birds', gold, group: 'canary-shared-group' },
      { input: 'Bruno counted 8 canaryzeta birds', gold, group: 'held-river' },
    )
    const found = await checkData(context, project)
    expect(withCode(found, 'DATA_GROUP_SHARED').map((entry) => entry.message)).toEqual([
      '1 group appears in both train (data/train/main.jsonl) and dev (data/dev/main.jsonl)',
      '1 group appears in both train (data/train/main.jsonl) and test (data/test/main.jsonl)',
    ])
    expectNoExampleText(found, ['canary-shared-group', 'held-river', 'canaryzeta', 'counted'])
  })
})

describe('DATA_VOCAB_SHARED', () => {
  it('reports declared vocabulary words shared by sets, without the words', async () => {
    const project = await copyFixture(fixture, { lock: false })
    const gold = ['name', 'other', 'number', 'other', 'other', 'other', 'other']
    await append(project, 'data/dev/main.jsonl', {
      input: 'Zebedee planted 3 trees in the garden',
      gold,
      group: 'dev-garden',
      vocab: ['Zebedee'],
    })
    await append(
      project,
      'data/train/main.jsonl',
      { input: 'Zebedee moved 3 boxes to the shelf', gold, group: 'train-shelf', vocab: ['Zebedee'] },
      { input: 'Marta moved 5 boxes to the shelf', gold, group: 'train-shelf', vocab: ['Marta'] },
      { input: 'Olga moved 5 boxes to the shelf', gold, group: 'train-shelf', vocab: ['Olga'] },
      { input: 'Nikolai moved 5 boxes to the shelf', gold, group: 'train-shelf' },
    )
    const found = await checkData(context, project)
    expect(withCode(found, 'DATA_VOCAB_SHARED').map((entry) => entry.message)).toEqual([
      '1 vocabulary word appears in both train (data/train/main.jsonl) and dev (data/dev/main.jsonl)',
      '2 vocabulary words appear in both train (data/train/main.jsonl) and test (data/test/main.jsonl)',
    ])
    expect(withCode(found, 'DATA_SPLIT_OVERLAP')).toEqual([])
    expectNoExampleText(found, ['zebedee', 'marta', 'olga'])
  })
})

describe('DATA_HASH_CHANGED', () => {
  it('reports one changed byte in a dev file, with the file and counts', async () => {
    const project = await copyFixture()
    const text = await readText(project, 'data/dev/main.jsonl')
    await writeFile(join(project.dir, 'data/dev/main.jsonl'), text.replace('planted 2 trees', 'planted 3 trees'))
    const found = await checkData(context, project)
    expect(found).toEqual([
      expect.objectContaining({
        code: 'DATA_HASH_CHANGED',
        file: 'data/dev/main.jsonl',
        message: 'data/dev/main.jsonl does not match the SHA-256 in data.lock.json (16 examples now, 16 recorded)',
      }),
    ])
    expectNoExampleText(found, ['ingrid', 'planted', 'trees'])
  })

  it('reports a changed test file through the digest, and files added or removed', async () => {
    const project = await copyFixture()
    const text = await readText(project, 'data/test/main.jsonl')
    await writeFile(join(project.dir, 'data/test/main.jsonl'), text.replace('baked 2 loaves', 'baked 3 loaves'))
    await cp(join(project.dir, 'data/dev/main.jsonl'), join(project.dir, 'data/dev/extra.jsonl'))
    await rm(join(project.dir, 'data/train/main.jsonl'))
    await cp(join(fixture, 'data/train/main.jsonl'), join(project.dir, 'data/train/renamed.jsonl'))
    const found = withCode(await checkData(context, project), 'DATA_HASH_CHANGED')
    expect(found.map((entry) => entry.message)).toEqual([
      'data/train/main.jsonl is in the train entry of data.lock.json but no longer exists',
      'data/train/renamed.jsonl is not in the train entry of data.lock.json',
      'data/dev/extra.jsonl is not in the dev entry of data.lock.json',
      'data/test/main.jsonl does not match the SHA-256 in data.lock.json (16 examples now, 16 recorded)',
    ])
    expectNoExampleText(found, ['marta', 'baked', 'loaves'])
  })

  it('never rewrites a recorded entry: the lock stays as it was until its entry is deleted by hand', async () => {
    const project = await copyFixture()
    const before = await readText(project, LOCK_FILE)
    await append(project, 'data/dev/main.jsonl', {
      input: 'Kenji planted 41 trees in the garden',
      gold: ['name', 'other', 'number', 'other', 'other', 'other', 'other'],
      group: 'dev-garden',
    })
    const step = await runDataStep(context, project)
    expect(step.diagnostics.map((entry) => entry.code)).toEqual(['DATA_HASH_CHANGED'])
    expect(await readText(project, LOCK_FILE)).toBe(before)
    const lock = parseLock(before)
    await writeFile(join(project.dir, LOCK_FILE), lockText({ ...lock, dev: undefined }))
    expect((await runDataStep(context, project)).diagnostics).toEqual([])
    expect(parseLock(await readText(project, LOCK_FILE))?.dev?.files['data/dev/main.jsonl']?.examples).toBe(17)
  })

  it('reports a lock file that does not parse, and leaves it alone', async () => {
    const project = await copyFixture()
    await writeFile(join(project.dir, LOCK_FILE), '{ "train": 1 }\n')
    const step = await runDataStep(context, project)
    expect(step.diagnostics).toEqual([
      expect.objectContaining({
        code: 'DATA_HASH_CHANGED',
        file: 'data.lock.json',
        message: 'data.lock.json is not a lock file, so no recorded hash can be compared',
      }),
    ])
    expect(await readText(project, LOCK_FILE)).toBe('{ "train": 1 }\n')
  })
})

describe('the poison fixture: checks take the test fingerprints from the lock', () => {
  it('finds a train copy of a real test example although the digest decodes nothing', async () => {
    const project = await copyFixture(poison)
    const lock = parseLock(await readText(project, LOCK_FILE))
    await writeFile(join(project.dir, LOCK_FILE), lockText({ ...lock, train: undefined }))
    await append(project, 'data/train/main.jsonl', {
      input: 'Marta baked 2 loaves in the kitchen',
      gold: ['name', 'other', 'number', 'other', 'other', 'other', 'other'],
      group: 'train-shelf',
      vocab: ['Marta'],
    })
    const found = await checkData(context, project)
    expect(found.map((entry) => entry.message)).toEqual([
      '1 example appears in both train (data/train/main.jsonl) and test (data/test/main.jsonl)',
      '1 vocabulary word appears in both train (data/train/main.jsonl) and test (data/test/main.jsonl)',
    ])
  })

  it('reports the undecodable rows once the test entry is gone, and records nothing', async () => {
    const project = await copyFixture(poison)
    const lock = parseLock(await readText(project, LOCK_FILE))
    const without = lockText({ ...lock, test: undefined })
    await writeFile(join(project.dir, LOCK_FILE), without)
    const step = await runDataStep(context, project)
    expect(step.diagnostics).toEqual([
      expect.objectContaining({
        code: 'DATA_ROW_INVALID',
        message: "data/test/main.jsonl: 16 rows are not a JSON { input, gold } row (counted by the guard's digest)",
      }),
    ])
    expectNoExampleText(step.diagnostics, ['poison', 'only promote'])
    expect(await readText(project, LOCK_FILE)).toBe(without)
  })
})

const names: Readonly<Record<SetKind, readonly string[]>> = {
  train: ['Alice', 'Bruno', 'Carmen', 'Dmitri'],
  dev: ['Ingrid', 'Jonas', 'Kenji'],
  test: ['Marta', 'Nikolai', 'Olga'],
}

function generator(kind: SetKind, count: number): DatasetGenerator {
  const pool = names[kind]
  return (random) =>
    Array.from({ length: count }, (_, index) => {
      const name = pool[Math.floor(random() * pool.length)] ?? 'Nobody'
      const amount = 10 + Math.floor(random() * 90)
      return {
        input: `${name} carried ${amount} crates on trip ${index}`,
        gold: ['name', 'other', 'number', 'other', 'other', 'other', 'number'],
        group: `${kind}-crates`,
      }
    })
}

/** The fixture's definitions with generators, in an empty temp folder. */
async function generatedProject(seed: number, dir?: string): Promise<Project> {
  const base = await loadProject(fixture)
  const data = {
    ...base.evaluation.data,
    seed,
    generate: { train: generator('train', 50), dev: generator('dev', 14), test: generator('test', 14) },
  }
  return { ...base, dir: dir ?? (await tempDir()), evaluation: { ...base.evaluation, data } }
}

async function setBytes(project: Project): Promise<string[]> {
  return Promise.all(
    ['train', 'dev', 'test'].map((kind) => readFile(join(project.dir, `data/${kind}/main.jsonl`), 'utf8')),
  )
}

describe('generators', () => {
  it('seed each set with (seed + j * 2654435769) mod 2^32 and write the pattern with * read as main', () => {
    expect([setSeed(1, 'train'), setSeed(1, 'dev'), setSeed(1, 'test')]).toEqual([1, 2_654_435_770, 1_013_904_243])
    expect(generatedFile('data/train/*.jsonl')).toBe('data/train/main.jsonl')
    expect(generatedFile('data/dev/part-?.jsonl')).toBe('data/dev/part-0.jsonl')
  })

  it('write the same bytes for the same seed, and different bytes for another seed', async () => {
    const first = await generatedProject(7)
    const second = await generatedProject(7)
    const other = await generatedProject(8)
    const written = await generateData(first)
    expect(written).toEqual(['data/train/main.jsonl', 'data/dev/main.jsonl', 'data/test/main.jsonl'])
    await generateData(second)
    await generateData(other)
    const bytes = await setBytes(first)
    expect(await setBytes(second)).toEqual(bytes)
    const others = await setBytes(other)
    for (const [index, text] of bytes.entries()) expect(others[index]).not.toBe(text)
    expect(bytes[0]?.split('\n')).toHaveLength(51)
  })

  it('make a data step pass and record the lock', async () => {
    const project = await generatedProject(3)
    const step = await runDataStep(context, project)
    expect(step.diagnostics).toEqual([])
    expect(step.written).toHaveLength(3)
    expect(step.lock.test?.files['data/test/main.jsonl']?.examples).toBe(14)
    expect(step.examples.train.main).toHaveLength(50)
    expect((await runDataStep(context, project)).written).toEqual([])
  })

  it('DATA_GENERATOR_CHANGED: a train or dev generator that no longer writes its file stops the data step', async () => {
    const project = await generatedProject(3)
    expect((await runDataStep(context, project)).diagnostics).toEqual([])
    const lock = await readText(project, LOCK_FILE)
    const { generate } = project.evaluation.data
    const edited = {
      ...project,
      evaluation: {
        ...project.evaluation,
        data: {
          ...project.evaluation.data,
          generate: { ...generate, train: generator('train', 51), test: generator('test', 15) },
        },
      },
    }
    const step = await runDataStep(context, edited)
    expect(step.diagnostics.map((entry) => [entry.code, entry.file])).toEqual([
      ['DATA_GENERATOR_CHANGED', 'data/train/main.jsonl'],
    ])
    expect(step.diagnostics[0]?.message).toBe(
      'data/train/main.jsonl is not what the train generator writes now (51 rows now, 50 in the file)',
    )
    expect(await readText(project, LOCK_FILE)).toBe(lock)
    expect(await readText(project, 'data/train/main.jsonl')).toHaveLength((await setBytes(project))[0]?.length ?? 0)
    expect((await checkData(context, edited)).filter((entry) => entry.code === 'DATA_GENERATOR_CHANGED')).toEqual([])
  })

  it('never rewrite an existing test set: a folder with any file is left alone', async () => {
    const dir = await tempDir()
    await mkdir(join(dir, 'data/test'), { recursive: true })
    await cp(join(fixture, 'data/test/main.jsonl'), join(dir, 'data/test/main.jsonl'))
    const before = await readFile(join(dir, 'data/test/main.jsonl'))
    const project = await generatedProject(5, dir)
    expect(await generateData(project)).toEqual(['data/train/main.jsonl', 'data/dev/main.jsonl'])
    expect(await readFile(join(dir, 'data/test/main.jsonl'))).toEqual(before)
    expect(await readdir(join(dir, 'data/test'))).toEqual(['main.jsonl'])

    const notes = await tempDir()
    await mkdir(join(notes, 'data/test'), { recursive: true })
    await writeFile(join(notes, 'data/test/notes.txt'), 'kept\n')
    expect(await generateData(await generatedProject(5, notes))).toEqual([
      'data/train/main.jsonl',
      'data/dev/main.jsonl',
    ])
    expect(await readdir(join(notes, 'data/test'))).toEqual(['notes.txt'])

    const dotfile = await tempDir()
    await mkdir(join(dotfile, 'data/test'), { recursive: true })
    await writeFile(join(dotfile, 'data/test/.keep'), '')
    expect(await generateData(await generatedProject(5, dotfile))).toEqual([
      'data/train/main.jsonl',
      'data/dev/main.jsonl',
    ])
    expect(await readdir(join(dotfile, 'data/test'))).toEqual(['.keep'])
  })

  it('write through io.ts, which creates a test file only when none exists and never replaces one', async () => {
    const project = await copyFixture()
    const before = await readText(project, 'data/test/main.jsonl')
    await expect(writeDataFile(project, 'data/test/main.jsonl', 'x\n', 'create')).rejects.toThrow('EEXIST')
    await expect(writeDataFile(project, 'data/test/main.jsonl', 'x\n', 'replace')).rejects.toThrow('DATA_TEST_READ')
    expect(await readText(project, 'data/test/main.jsonl')).toBe(before)
  })
})

describe('listSetFiles', () => {
  it('matches the file name with fs.glob: no dotfiles, no folders, nothing below the folder', async () => {
    const dir = await tempDir()
    await mkdir(join(dir, 'data/dev/nested'), { recursive: true })
    for (const name of ['b.jsonl', 'a.jsonl', '.hidden.jsonl', 'notes.txt', 'nested/c.jsonl']) {
      await writeFile(join(dir, 'data/dev', name), '')
    }
    await mkdir(join(dir, 'data/dev/folder.jsonl'))
    const project = { dir }
    expect(await listSetFiles(project, 'data/dev/*.jsonl')).toEqual(['data/dev/a.jsonl', 'data/dev/b.jsonl'])
    expect(await listSetFiles(project, 'data/dev/?.jsonl')).toEqual(['data/dev/a.jsonl', 'data/dev/b.jsonl'])
    expect(await listSetFiles(project, 'data/dev/.*.jsonl')).toEqual(['data/dev/.hidden.jsonl'])
    expect(await listSetFiles(project, 'data/dev/**')).toEqual([
      'data/dev/a.jsonl',
      'data/dev/b.jsonl',
      'data/dev/notes.txt',
    ])
    expect(await listSetFiles(project, 'data/missing/*.jsonl')).toEqual([])
    await expect(listSetFiles(project, 'data/*/main.jsonl')).rejects.toThrow('DEFINE_SET_FOLDER')
  })

  it('matches only * and ? as wildcards for plaintext and sealed filenames', async () => {
    const dir = await tempDir()
    const folder = 'data/test'
    await mkdir(join(dir, folder), { recursive: true })
    for (const name of ['holdout[1]', 'holdout1', 'part{a,b}', 'parta', 'sum+(1)', 'sum1']) {
      for (const suffix of ['.jsonl', '.jsonl.enc']) await writeFile(join(dir, folder, `${name}${suffix}`), '')
    }
    for (const name of ['holdout[1]', 'part{a,b}', 'sum+(1)']) {
      for (const suffix of ['.jsonl', '.jsonl.enc']) {
        expect(await listSetFiles({ dir }, `${folder}/${name}${suffix}`)).toEqual([`${folder}/${name}${suffix}`])
      }
    }
    expect(await listSetFiles({ dir }, `${folder}/holdout[?].jsonl`)).toEqual([`${folder}/holdout[1].jsonl`])
  })
})

describe('parseRow', () => {
  it('accepts valid string and object inputs, all gold shapes, and optional fields while dropping unknown keys', () => {
    expect(parseRow('{"input":"hi","gold":"ok","extra":123}')).toEqual({ input: 'hi', gold: 'ok' })
    expect(parseRow('{"input":"hi","gold":["a","b"],"group":"g","vocab":["x","y"],"expect":null}')).toEqual({
      input: 'hi',
      gold: ['a', 'b'],
      group: 'g',
      vocab: ['x', 'y'],
      expect: null,
    })
    expect(parseRow('{"input":"hi","gold":[0.5,1.25],"expect":false}')).toEqual({
      input: 'hi',
      gold: [0.5, 1.25],
      expect: false,
    })
    expect(parseRow('{"input":"hi","gold":[]}')).toEqual({ input: 'hi', gold: [] })
    expect(parseRow('{"input":{"text":"hi","extra":1},"gold":"ok"}')).toEqual({
      input: { text: 'hi' },
      gold: 'ok',
    })
    expect(parseRow('{"input":{"text":"hi","flags":{"cap":[true,false]}},"gold":"ok"}')).toEqual({
      input: { text: 'hi', flags: { cap: [true, false] } },
      gold: 'ok',
    })
  })

  it('rejects malformed JSON and invalid field shapes', () => {
    for (const line of [
      '{not json',
      'null',
      '[]',
      '"string"',
      '{"input":"hi"}',
      '{"gold":"ok"}',
      '{"input":123,"gold":"ok"}',
      '{"input":[],"gold":"ok"}',
      '{"input":{"text":1},"gold":"ok"}',
      '{"input":{"text":"hi","flags":null},"gold":"ok"}',
      '{"input":{"text":"hi","flags":[]},"gold":"ok"}',
      '{"input":{"text":"hi","flags":{"a":[true,1]}},"gold":"ok"}',
      '{"input":{"text":"hi","flags":{"a":"yes"}},"gold":"ok"}',
      '{"input":"hi","gold":null}',
      '{"input":"hi","gold":42}',
      '{"input":"hi","gold":["a",1]}',
      '{"input":"hi","gold":[1,"a"]}',
      '{"input":"hi","gold":[true]}',
      '{"input":"hi","gold":"ok","group":null}',
      '{"input":"hi","gold":"ok","group":1}',
      '{"input":"hi","gold":"ok","vocab":"word"}',
      '{"input":"hi","gold":"ok","vocab":["word",2]}',
    ]) {
      expect(parseRow(line), line).toBeUndefined()
    }
  })

  it('handles __proto__ keys safely without polluting prototypes', () => {
    expect(parseRow('{"__proto__":{"input":"x","gold":"y"}}')).toBeUndefined()
    const dropped = parseRow('{"input":"a","gold":"b","__proto__":{"polluted":true}}')
    expect(dropped).toEqual({ input: 'a', gold: 'b' })
    expect(Object.hasOwn(dropped ?? {}, '__proto__')).toBe(false)
    expect('polluted' in {}).toBe(false)

    const withProtoFlag = parseRow('{"input":{"text":"a","flags":{"__proto__":[true,false]}},"gold":"b"}')
    expect(withProtoFlag).toBeDefined()
    if (withProtoFlag !== undefined && typeof withProtoFlag.input !== 'string') {
      const flags = withProtoFlag.input.flags
      expect(flags).toBeDefined()
      expect(Object.getPrototypeOf(flags)).toBe(Object.prototype)
      expect(Object.hasOwn(flags ?? {}, '__proto__')).toBe(true)
      expect(Object.getOwnPropertyDescriptor(flags ?? {}, '__proto__')?.value).toEqual([true, false])
    }
    expect('polluted' in {}).toBe(false)
  })
})

describe('checkShared', () => {
  it('reports identical sorted files regardless of which set map is larger', () => {
    const empty = new Map<string, readonly string[]>()
    const big = new Map<string, readonly string[]>()
    for (let index = 0; index < 200; index++) big.set(`only-big-${index}`, ['data/big.jsonl'])
    big.set('shared-1', ['data/z.jsonl', 'data/a.jsonl'])
    big.set('shared-2', ['data/a.jsonl'])
    const small = new Map<string, readonly string[]>([
      ['shared-1', ['data/dev-b.jsonl']],
      ['shared-2', ['data/dev-a.jsonl']],
      ['only-small', ['data/dev-c.jsonl']],
    ])
    const facts: DataFacts = {
      train: {
        kind: 'train',
        pattern: 'data/train/*.jsonl',
        files: {},
        fingerprints: { inputs: big, groups: empty, vocabulary: empty },
      },
      dev: {
        kind: 'dev',
        pattern: 'data/dev/*.jsonl',
        files: {},
        fingerprints: { inputs: small, groups: empty, vocabulary: empty },
      },
      test: {
        kind: 'test',
        pattern: 'data/test/*.jsonl',
        files: {},
        fingerprints: { inputs: big, groups: empty, vocabulary: empty },
      },
    }
    expect(checkShared(facts, 'inputs').map((entry) => entry.message)).toEqual([
      '2 examples appear in both train (data/a.jsonl, data/z.jsonl) and dev (data/dev-a.jsonl, data/dev-b.jsonl)',
      '202 examples appear in both train (data/a.jsonl, data/big.jsonl, data/z.jsonl) and test (data/a.jsonl, data/big.jsonl, data/z.jsonl)',
      '2 examples appear in both dev (data/dev-a.jsonl, data/dev-b.jsonl) and test (data/a.jsonl, data/z.jsonl)',
    ])
  })
})
