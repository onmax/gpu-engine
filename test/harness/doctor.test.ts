import { appendFile, cp, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { DIAGNOSTICS_DOC, renderDiagnostics } from '../../scripts/diagnostics.ts'
import { main } from '../../src/cli/main.ts'
import { diagnostics } from '../../src/errors.ts'
import type { DiagnosticCode } from '../../src/errors.ts'
import { parseRows } from '../../src/harness/io.ts'
import { inputText } from '../../src/harness/sealed.ts'

/**
 * Every call of a function the user's eval file supplies (metric, decode, baselines, generators), with its path in the
 * definition and its arguments as JSON. The loaded project is rebuilt with each function wrapped.
 */
const { calls, instrument } = vi.hoisted(() => {
  const recorded: { path: string; args: string }[] = []
  const wrap = (value: unknown, path: string): unknown => {
    if (typeof value === 'function') {
      return (...args: unknown[]) => {
        recorded.push({ path, args: JSON.stringify(args) })
        return Reflect.apply(value, undefined, args)
      }
    }
    if (Array.isArray(value)) return value.map((item, index) => wrap(item, `${path}.${index}`))
    if (typeof value !== 'object' || value === null) return value
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, wrap(item, `${path}.${key}`)]))
  }
  return {
    calls: recorded,
    instrument: <P extends { evaluation: unknown }>(project: P): P => ({
      ...project,
      evaluation: wrap(project.evaluation, 'eval'),
    }),
  }
})

vi.mock('../../src/harness/project.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/harness/project.ts')>()
  return { ...actual, loadProject: async (dir: string) => instrument(await actual.loadProject(dir)) }
})

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-doctor-'))
  temps.push(dir)
  return dir
}

async function copyOf(source: string): Promise<string> {
  const dir = await tempDir()
  await cp(source, dir, { recursive: true })
  return dir
}

async function cli(dir: string, ...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: dir, print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

async function edit(path: string, from: string, to: string): Promise<void> {
  const text = await readFile(path, 'utf8')
  expect(text).toContain(from)
  await writeFile(path, text.replace(from, to))
}

async function editJson(path: string, change: (value: Record<string, unknown>) => void): Promise<void> {
  const value: unknown = JSON.parse(await readFile(path, 'utf8'))
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new TypeError(`${path} is no object`)
  const record = { ...value }
  change(record)
  await writeFile(path, JSON.stringify(record))
}

/** What the fixture's rows hold and no message may print: every input, group and `vocab` word, per set. */
async function exampleText(): Promise<{ readonly all: string[]; readonly test: string[] }> {
  const all: string[] = []
  const test: string[] = []
  for (const set of ['train', 'dev', 'test']) {
    const file = `data/${set}/main.jsonl`
    for (const example of parseRows(file, await readFile(join(fixture, file), 'utf8'))) {
      const values = [inputText(example.input), ...(example.group === undefined ? [] : [example.group])]
      values.push(...(example.vocab ?? []))
      all.push(...values)
      if (set === 'test') test.push(...values)
    }
  }
  return { all: [...new Set(all)], test: [...new Set(test)] }
}

function escape(value: string): string {
  return value.replaceAll(/[.*+?^${}()|[\]\\]/gu, '\\$&')
}

/** The values of `values` that `text` holds as whole words. */
function found(values: readonly string[], text: string): string[] {
  return values.filter((value) => new RegExp(`(?<![\\p{L}\\p{N}-])${escape(value)}(?![\\p{L}\\p{N}-])`, 'u').test(text))
}

let examples: Awaited<ReturnType<typeof exampleText>>
let promoted = ''

beforeAll(async () => {
  examples = await exampleText()
  expect(examples.test.length).toBeGreaterThan(16)
  promoted = await copyOf(fixture)
  expect((await cli(promoted, 'loop')).code).toBe(0)
  expect((await cli(promoted, 'promote')).code).toBe(0)
}, 120_000)

beforeEach(() => {
  calls.length = 0
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

type Base = 'fixture' | 'promoted' | 'shipped'

const model = 'tag.model.ts'
const evaluation = 'tag.eval.ts'

/** Builds a promoted copy the way the template build does: package.json, and dist/index.mjs holding the weights. */
async function ship(dir: string): Promise<void> {
  await edit(
    join(dir, evaluation),
    'parity: { tolerance: 1e-3 },',
    "parity: { tolerance: 1e-3 },\n  ship: { brotliBytes: 40_000, files: ['dist/index.mjs'] },",
  )
  const manifest = { name: 'project-tag', version: '0.0.0', private: true, type: 'module', files: ['dist'] }
  await writeFile(join(dir, 'package.json'), `${JSON.stringify(manifest, null, 2)}\n`)
  const hex = (await readFile(join(dir, 'weights/project-tag.bin'))).toString('hex')
  await mkdir(join(dir, 'dist'))
  await writeFile(join(dir, 'dist/index.mjs'), `const weightsHex = '${hex}'\nexport { weightsHex }\n`)
}

async function base(kind: Base): Promise<string> {
  const dir = await copyOf(kind === 'fixture' ? fixture : promoted)
  if (kind === 'shipped') await ship(dir)
  return dir
}

/** One fixture per code doctor can emit: the package it starts from and the change that makes doctor report it. */
const cases: [DiagnosticCode, Base, (dir: string) => Promise<void>][] = [
  ['PROJECT_FILE_MISSING', 'fixture', (dir) => rm(join(dir, model))],
  ['PROJECT_FILE_AMBIGUOUS', 'fixture', (dir) => cp(join(dir, model), join(dir, 'other.model.ts'))],
  ['PROJECT_EXPORT_INVALID', 'fixture', (dir) => writeFile(join(dir, model), 'export default 1\n')],
  ['PROJECT_IMPORT_FAILED', 'fixture', (dir) => writeFile(join(dir, evaluation), "throw new Error('broken')\n")],
  [
    'DEFINE_NET_ORDER',
    'fixture',
    (dir) => edit(join(dir, model), 'net: [l.embed({ size: 8 }),', 'net: [l.dense({ size: 8, activation: "relu" }),'),
  ],
  ['DEFINE_LAYER_SHAPE', 'fixture', (dir) => edit(join(dir, model), 'taps: 3', 'taps: 2')],
  ['DEFINE_FEATURE_ROW', 'fixture', (dir) => edit(join(dir, model), 'k: 2', 'k: 0')],
  ['DEFINE_HEAD_LABELS', 'fixture', (dir) => edit(join(dir, model), "'number', 'name', 'other'", "'other', 'other'")],
  ['DEFINE_BUDGET_EXCEEDED', 'fixture', (dir) => edit(join(dir, model), 'macsPerToken: 1_000', 'macsPerToken: 10')],
  ['DEFINE_SET_FOLDER', 'fixture', (dir) => edit(join(dir, evaluation), "'data/train/*.jsonl'", "'data/more/*.jsonl'")],
  [
    'DATA_TEST_READ',
    'fixture',
    async (dir) => {
      await mkdir(join(dir, 'src'))
      await writeFile(join(dir, 'src/peek.ts'), "export const peek = 'data/test/main.jsonl'\n")
    },
  ],
  ['DATA_SET_MISSING', 'fixture', (dir) => rm(join(dir, 'data/dev/main.jsonl'))],
  ['DATA_SET_TOO_SMALL', 'fixture', (dir) => edit(join(dir, evaluation), 'train: 40,', 'train: 4_000,')],
  ['DATA_ROW_INVALID', 'fixture', (dir) => appendFile(join(dir, 'data/dev/main.jsonl'), 'not a row\n')],
  [
    'DATA_LABEL_UNKNOWN',
    'fixture',
    (dir) => appendFile(join(dir, 'data/dev/main.jsonl'), '{"input":"Oslo","gold":["place"],"group":"dev-unknown"}\n'),
  ],
  [
    'DATA_SPLIT_OVERLAP',
    'fixture',
    async (dir) => {
      const [first = ''] = (await readFile(join(dir, 'data/dev/main.jsonl'), 'utf8')).split('\n')
      await appendFile(join(dir, 'data/train/main.jsonl'), `${first}\n`)
    },
  ],
  [
    'DATA_GROUP_SHARED',
    'fixture',
    (dir) =>
      appendFile(
        join(dir, 'data/train/main.jsonl'),
        '{"input":"zq zq","gold":["other","other"],"group":"dev-garden"}\n',
      ),
  ],
  [
    'DATA_VOCAB_SHARED',
    'fixture',
    (dir) =>
      appendFile(
        join(dir, 'data/train/main.jsonl'),
        '{"input":"zq Ingrid","gold":["other","name"],"group":"train-zq","vocab":["Ingrid"]}\n',
      ),
  ],
  ['DATA_HASH_CHANGED', 'fixture', (dir) => appendFile(join(dir, 'data/dev/main.jsonl'), '\n')],
  ['GATE_FILE_INVALID', 'fixture', (dir) => writeFile(join(dir, 'gate.json'), '{\n')],
  ['BUDGET_BYTES_EXCEEDED', 'promoted', (dir) => edit(join(dir, model), 'brotliBytes: 4_000', 'brotliBytes: 100')],
  ['VERIFY_REPORT_INVALID', 'promoted', (dir) => writeFile(join(dir, 'report.json'), '{}\n')],
  [
    'VERIFY_WEIGHTS_CHANGED',
    'promoted',
    async (dir) => {
      const path = join(dir, 'weights/project-tag.bin')
      const bytes = await readFile(path)
      bytes[bytes.length - 1] = (bytes.at(-1) ?? 0) ^ 1
      await writeFile(path, bytes)
    },
  ],
  [
    'VERIFY_SCORE_CHANGED',
    'promoted',
    (dir) =>
      editJson(join(dir, 'gate.json'), (gate) => {
        const entry = gate.promoted
        if (typeof entry !== 'object' || entry === null) throw new TypeError('nothing promoted')
        gate.promoted = { ...entry, dev: { main: 0.123 } }
      }),
  ],
  ['VERIFY_READS_MISSING', 'promoted', (dir) => writeFile(join(dir, 'reads.jsonl'), '')],
  ['VERIFY_FILE_STALE', 'promoted', (dir) => appendFile(join(dir, 'MODEL_CARD.md'), '\nEdited by hand.\n')],
  // A package.json that does not parse stops Node before doctor runs: it cannot import the model file.
  ['SHIP_PACKAGE_INVALID', 'shipped', (dir) => rm(join(dir, 'package.json'))],
  [
    'SHIP_DEPENDENCY_FOUND',
    'shipped',
    (dir) => editJson(join(dir, 'package.json'), (manifest) => (manifest.dependencies = { 'left-pad': '1.3.0' })),
  ],
  [
    'SHIP_BUILD_STALE',
    'shipped',
    (dir) => writeFile(join(dir, 'dist/index.mjs'), "const weightsHex = ''\nexport { weightsHex }\n"),
  ],
  ['SHIP_FILE_NOT_ALLOWED', 'shipped', (dir) => writeFile(join(dir, 'dist/index.mjs.map'), '{}\n')],
  ['SHIP_SIZE_EXCEEDED', 'shipped', (dir) => edit(join(dir, evaluation), 'brotliBytes: 40_000', 'brotliBytes: 100')],
]

describe('gpu-engine doctor', () => {
  it('passes on the fixture package, with a note that nothing is promoted', async () => {
    const dir = await copyOf(fixture)
    const { code, out, err } = await cli(dir, 'doctor')
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(out).toContain('pass  data: the section 7 data checks found nothing')
    expect(out).toContain('note  report.json: nothing promoted yet')
    expect(out.split('\n').at(-1)).toBe('doctor: pass')
  })

  it('passes on a promoted package and checks its report', async () => {
    const dir = await copyOf(promoted)
    const { code, out, err } = await cli(dir, 'doctor')
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(out).toMatch(/^pass {2}report\.json: agrees with the model file, weights\/project-tag\.bin/mu)
    expect(out).toMatch(/^pass {2}budget: weights\/project-tag\.bin is \d+ Brotli bytes/mu)
  })

  it.each(cases)('reports %s with its why and fix, exits 1 and prints no example', async (code, kind, change) => {
    const dir = await base(kind)
    await change(dir)
    const result = await cli(dir, 'doctor')
    expect(result.code).toBe(1)
    const { why, fix } = diagnostics[code]
    expect(result.err).toMatch(new RegExp(`^${code}\\b.*\\n {2}why: ${escape(why)}\\n {2}fix: ${escape(fix)}$`, 'mu'))
    expect(result.out.split('\n').at(-1)).toMatch(/^doctor: \d+ findings?$/u)
    expect(found(examples.all, `${result.out}\n${result.err}`)).toEqual([])
  })

  it('notes a model file changed after promotion instead of reporting it, so tuning never pushes a promote', async () => {
    const dir = await copyOf(promoted)
    await edit(join(dir, model), "l.dense({ size: 8, activation: 'relu' })", "l.dense({ size: 6, activation: 'relu' })")
    const { code, out, err } = await cli(dir, 'doctor')
    expect(err).toBe('')
    expect(code).toBe(0)
    const { definition } = JSON.parse(await readFile(join(dir, 'report.json'), 'utf8'))
    expect(out).toMatch(
      new RegExp(
        `^note {2}report\\.json: the model file hashes to [0-9a-f]{16}, the promotion was from ${definition}; expected while tuning\\. \`promote --verify\` \\(CI\\) fails with WEIGHTS_DEFINITION_MISMATCH until you promote once when the tuning is done$`,
        'mu',
      ),
    )
    expect(out.split('\n').at(-1)).toBe('doctor: pass')
  })

  it('passes on a fresh package with empty data folders and generators, and writes no data and no lock', async () => {
    const dir = await tempDir()
    await cp(join(fixture, model), join(dir, model))
    const source = await readFile(join(fixture, evaluation), 'utf8')
    const row =
      '{ input: `Ada counted ${Math.floor(random() * 90) + 10} cups`, gold: ["name", "other", "number", "other"] }'
    const generated = source.replace(
      'seed: 1,',
      `seed: 1,\n    generate: {\n      train: (random) => Array.from({ length: 40 }, () => (${row})),\n      dev: (random) => Array.from({ length: 12 }, () => (${row})),\n      test: (random) => Array.from({ length: 12 }, () => (${row})),\n    },`,
    )
    expect(generated).not.toBe(source)
    await writeFile(join(dir, evaluation), generated)
    for (const set of ['train', 'dev', 'test']) await mkdir(join(dir, 'data', set), { recursive: true })

    const { code, out, err } = await cli(dir, 'doctor')
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(out).toContain('note  data: train, dev, test have no files yet; `gpu-engine loop` will generate them')
    for (const set of ['train', 'dev', 'test']) expect(await readdir(join(dir, 'data', set))).toEqual([])
    expect(await readdir(dir)).not.toContain('data.lock.json')
    expect(calls.filter(({ path }) => path.startsWith('eval.data.generate'))).toEqual([])
  })

  it('still reports DATA_SET_MISSING for an empty set when no generator is declared', async () => {
    const dir = await copyOf(fixture)
    await rm(join(dir, 'data/test/main.jsonl'))
    const { code, err } = await cli(dir, 'doctor')
    expect(code).toBe(1)
    expect(err).toMatch(/^DATA_SET_MISSING: 0 files match data\/test\/\*\.jsonl/mu)
  })

  it('notes the sets data.lock.json does not record yet, and does not write the lock', async () => {
    const dir = await copyOf(fixture)
    await rm(join(dir, 'data.lock.json'))
    const { code, out } = await cli(dir, 'doctor')
    expect(code).toBe(0)
    expect(out).toContain('note  data.lock.json: no entry for train, dev, test yet')
    expect(await readdir(dir)).not.toContain('data.lock.json')
  })

  it('runs the ship checks on a built package, and notes when nothing is built or the eval has no ship options', async () => {
    const built = await base('shipped')
    const shipped = await cli(built, 'doctor')
    expect(shipped.err).toBe('')
    expect(shipped.code).toBe(0)
    expect(shipped.out).toContain('pass  ship checks: nothing found')

    const unbuilt = await cli(await copyOf(promoted), 'doctor')
    expect(unbuilt.code).toBe(0)
    expect(unbuilt.out).toContain('note  ship checks: no dist/ folder, nothing built to check')

    // A fresh copy: the eval module of `built` is already imported, and the import is cached by path.
    const bare = await base('shipped')
    await edit(join(bare, evaluation), "ship: { brotliBytes: 40_000, files: ['dist/index.mjs'] },", '')
    const optionless = await cli(bare, 'doctor')
    expect(optionless.code).toBe(0)
    expect(optionless.out).toContain('pass  ship checks: nothing found')
    expect(optionless.out).toContain(
      'note  ship checks: the eval file has no `ship`, so the file and size checks did not run',
    )
  })

  it('runs the level 3 checks when gate.json is at level 3: a package that was never sealed fails them', async () => {
    const dir = await copyOf(fixture)
    await writeFile(join(dir, 'gate.json'), JSON.stringify({ level: 3, promoted: null }))
    const { code, err } = await cli(dir, 'doctor')
    expect(code).toBe(1)
    expect(err).toContain('SEAL_PLAINTEXT_FOUND (data/test/main.jsonl)')
    expect(err).toContain('SEAL_LOCK_INVALID')
    expect(err).toContain('SEAL_WORKFLOW_MISSING')
  })

  it('DATA_TEST_READ: calls no function the package supplies, so no user callback gets a test row', async () => {
    for (const dir of [await copyOf(fixture), await copyOf(promoted)]) {
      calls.length = 0
      const { code } = await cli(dir, 'doctor')
      expect(code).toBe(0)
      expect(calls.filter(({ args }) => found(examples.test, args).length > 0)).toEqual([])
      expect(calls).toEqual([])
    }
  })

  it('appends only its digest row to reads.jsonl and counts no read', async () => {
    const dir = await copyOf(promoted)
    const before = await readFile(join(dir, 'reads.jsonl'), 'utf8')
    expect((await cli(dir, 'doctor')).code).toBe(0)
    const after = await readFile(join(dir, 'reads.jsonl'), 'utf8')
    expect(after.startsWith(before)).toBe(true)
    const added = after
      .slice(before.length)
      .split('\n')
      .filter((line) => line !== '')
      .map((line): unknown => JSON.parse(line))
    expect(added).toEqual([expect.objectContaining({ kind: 'digest', command: 'doctor', outcome: 'ok' })])
  })
})

describe('docs/diagnostics.md', () => {
  it('is in sync with src/errors.ts (run `pnpm docs:diagnostics` to regenerate)', async () => {
    expect(await readFile(DIAGNOSTICS_DOC, 'utf8')).toBe(renderDiagnostics())
  })

  it('gives every prefix a named heading, never the bare prefix', () => {
    const headings = renderDiagnostics()
      .split('\n')
      .filter((line) => line.startsWith('## '))
    expect(headings.filter((line) => /^## [A-Z]+$/u.test(line))).toEqual([])
    expect(headings).toContain('## Scaffolding, `gpu-engine new`')
  })

  it.each(Object.entries(diagnostics))('lists %s with a non-empty why and fix', (code, { why, fix }) => {
    expect(why.trim()).not.toBe('')
    expect(fix.trim()).not.toBe('')
    expect(renderDiagnostics()).toContain(`### ${code}\n\nWhy: ${why}\n\nFix: ${fix}\n`)
  })
})
