// The traps an agent meets in its second tuning session (SPEC.md section 6): an edited generator, the git state a try
// records, and the harness's own state files when they are broken or old.

import { execFile } from 'node:child_process'
import { appendFile, cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { lockHashes, staleReason } from '../../src/harness/loop.ts'
import type { Candidate } from '../../src/harness/loop.ts'

const run = promisify(execFile)
const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

async function copyFixture(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-tuning-'))
  temps.push(dir)
  await cp(fixture, dir, { recursive: true })
  return dir
}

async function cli(dir: string, ...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: dir, print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

async function text(dir: string, file: string): Promise<string> {
  try {
    return await readFile(join(dir, file), 'utf8')
  } catch {
    return ''
  }
}

const reversed = (map: Readonly<Record<string, string>>) => Object.fromEntries(Object.entries(map).toReversed())
const rows = (body: string) => body.split('\n').filter((line) => line !== '')

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

/**
 * The fixture with train and dev generators and only its test entry in the lock: names and groups no other set
 * holds, and `TRAIN_ROWS` / `DEV_ROWS` as the lines a test edits to change a generator.
 */
async function generatedPackage(): Promise<string> {
  const dir = await copyFixture()
  const source = await text(dir, 'tag.eval.ts')
  const generators = [
    'const TRAIN_ROWS = 48',
    'const DEV_ROWS = 16',
    'function crates(names: readonly string[], group: string, count: number) {',
    '  return (random: () => number) =>',
    '    Array.from({ length: count }, (_, index) => {',
    '      const name = names[Math.floor(random() * names.length)] ?? names[0] ?? ""',
    '      return {',
    '        input: `${name} carried ${10 + Math.floor(random() * 90)} crates on trip ${index}`,',
    '        gold: ["name", "other", "number", "other", "other", "other", "number"],',
    '        group,',
    '        vocab: [name],',
    '      }',
    '    })',
    '}',
    '',
  ].join('\n')
  const generate =
    'seed: 1,\n    generate: {\n      train: crates(["Alma", "Boris", "Cyrus"], "train-crates", TRAIN_ROWS),\n      dev: crates(["Dagny", "Emeka"], "dev-crates", DEV_ROWS),\n    },'
  const edited = source.replace('export default', `${generators}\nexport default`).replace('seed: 1,', generate)
  expect(edited).toContain('TRAIN_ROWS),')
  await writeFile(join(dir, 'tag.eval.ts'), edited)
  await rm(join(dir, 'data/train'), { recursive: true })
  await rm(join(dir, 'data/dev'), { recursive: true })
  const lock: { test?: unknown } = JSON.parse(await text(dir, 'data.lock.json'))
  await writeFile(join(dir, 'data.lock.json'), `${JSON.stringify({ test: lock.test }, null, 2)}\n`)
  return dir
}

async function editEval(dir: string, from: string, to: string): Promise<void> {
  const source = await text(dir, 'tag.eval.ts')
  expect(source).toContain(from)
  await writeFile(join(dir, 'tag.eval.ts'), source.replace(from, to))
}

/** A copy of `dir` in a new folder, so the edited eval file is imported fresh (imports are cached by path). */
async function moved(dir: string): Promise<string> {
  const next = await mkdtemp(join(tmpdir(), 'gpu-engine-tuning-'))
  temps.push(next)
  await cp(dir, next, { recursive: true })
  return next
}

describe('stale generators', () => {
  it('DATA_GENERATOR_CHANGED: an edited train generator stops loop before training, and nothing is rewritten', async () => {
    const first = await generatedPackage()
    expect((await cli(first, 'loop')).code).toBe(0)
    expect(rows(await text(first, 'data/train/main.jsonl'))).toHaveLength(48)

    await editEval(first, 'const TRAIN_ROWS = 48', 'const TRAIN_ROWS = 50')
    const dir = await moved(first)
    const lock = await text(dir, 'data.lock.json')
    const train = await text(dir, 'data/train/main.jsonl')
    const { code, err, out } = await cli(dir, 'loop', '--log', 'more rows')
    expect(code).toBe(1)
    expect(err).toMatch(/^DATA_GENERATOR_CHANGED \(data\/train\/main\.jsonl\): /mu)
    expect(err).not.toMatch(/data\/dev\/main\.jsonl/u)
    expect(out).not.toMatch(/^train: /mu)
    expect(await text(dir, 'data.lock.json')).toBe(lock)
    expect(await text(dir, 'data/train/main.jsonl')).toBe(train)
    expect(rows(await text(dir, 'tries.jsonl'))).toHaveLength(1)
  })

  it('loop --regenerate train rewrites the train file and its lock entry, never the test set, then trains', async () => {
    const first = await generatedPackage()
    expect((await cli(first, 'loop')).code).toBe(0)
    await editEval(first, 'const TRAIN_ROWS = 48', 'const TRAIN_ROWS = 50')
    const dir = await moved(first)
    const testRows = await text(dir, 'data/test/main.jsonl')
    const testEntry: unknown = JSON.parse(await text(dir, 'data.lock.json')).test

    const { code, out, err } = await cli(dir, 'loop', '--regenerate', 'train', '--log', 'more rows')
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(out).toContain('data: regenerated data/train/main.jsonl and removed the train entry of data.lock.json')
    expect(rows(await text(dir, 'data/train/main.jsonl'))).toHaveLength(50)
    const lock = JSON.parse(await text(dir, 'data.lock.json'))
    expect(lock.train.files['data/train/main.jsonl'].examples).toBe(50)
    expect(lock.test).toEqual(testEntry)
    expect(await text(dir, 'data/test/main.jsonl')).toBe(testRows)
    expect(rows(await text(dir, 'tries.jsonl'))).toHaveLength(2)
    expect((await cli(dir, 'loop')).code).toBe(0)
  })

  it('refuses to regenerate the test set, a set without a generator, or with --fail: CLI_FLAG_INVALID', async () => {
    const dir = await generatedPackage()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const before = [await text(dir, 'data/test/main.jsonl'), await text(dir, 'data.lock.json')]
    for (const value of ['test', 'train,test', 'table', '', 'dev,dev']) {
      const { code, err } = await cli(dir, 'loop', '--regenerate', value)
      expect(code, value).toBe(1)
      expect(err, value).toMatch(/^CLI_FLAG_INVALID: --regenerate /u)
    }
    const fail = await cli(dir, 'loop', '--regenerate', 'dev', '--fail')
    expect(fail.code).toBe(1)
    expect(fail.err).toMatch(/^CLI_FLAG_INVALID: /u)
    expect([await text(dir, 'data/test/main.jsonl'), await text(dir, 'data.lock.json')]).toEqual(before)

    const plain = await copyFixture()
    const none = await cli(plain, 'loop', '--regenerate', 'dev')
    expect(none.code).toBe(1)
    expect(none.err).toMatch(/^CLI_FLAG_INVALID: --regenerate dev: the eval file declares no dev generator/u)
  })
})

describe('the git state of a try', () => {
  it('is clean after a commit although loop appends to reads.jsonl and tries.jsonl, and dirty after an edit', async () => {
    const dir = await copyFixture()
    await writeFile(join(dir, '.gitignore'), '.gpu-engine/\n')
    const git = (...args: string[]) =>
      run('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false', ...args], { cwd: dir })
    await git('init', '-q')
    await git('add', '-A')
    await git('commit', '-q', '-m', 'fixture')

    expect((await cli(dir, 'loop')).code).toBe(0)
    expect((await cli(dir, 'loop')).code).toBe(0)
    await appendFile(join(dir, 'tag.model.ts'), '\n')
    expect((await cli(dir, 'loop')).code).toBe(0)
    const tries = rows(await text(dir, 'tries.jsonl')).map((line) => JSON.parse(line))
    expect(tries.map((row) => row.dirty)).toEqual([false, false, true])
    expect(tries[0].commit).toMatch(/^[0-9a-f]{40}$/u)
  })
})

describe('broken or old state files', () => {
  it('PROJECT_STATE_INVALID: a half-written last line of tries.jsonl stops loop and --mark, and changes nothing', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    await appendFile(join(dir, 'tries.jsonl'), '{"at":"2026-11-22T')
    const before = await text(dir, 'tries.jsonl')
    for (const args of [['loop'], ['loop', '--mark', 'kept']]) {
      const { code, err, out } = await cli(dir, ...args)
      expect(code).toBe(1)
      expect(err).toMatch(/^PROJECT_STATE_INVALID \(tries\.jsonl:2\): /u)
      expect(out).not.toMatch(/^train: /mu)
    }
    expect(await text(dir, 'tries.jsonl')).toBe(before)
  })

  it('PROJECT_STATE_INVALID: a tries row from an older key list', async () => {
    const dir = await copyFixture()
    await writeFile(join(dir, 'tries.jsonl'), '{"at":"x","idea":"","status":null}\n')
    const { code, err } = await cli(dir, 'loop', '--mark', 'kept')
    expect(code).toBe(1)
    expect(err).toMatch(/^PROJECT_STATE_INVALID \(tries\.jsonl:1\): /u)
  })

  it.each([
    ['not JSON', '{"definition":'],
    ['an older format', '{"definition":"0123456789abcdef","data":{}}'],
    ['a list', '[]'],
  ])('PROJECT_STATE_INVALID: a candidate.json that is %s', async (_name, body) => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    await writeFile(join(dir, '.gpu-engine/candidate.json'), body)
    for (const args of [['loop', '--fail'], ['promote']]) {
      const { code, err } = await cli(dir, ...args)
      expect(code).toBe(1)
      expect(err).toMatch(/^PROJECT_STATE_INVALID \(\.gpu-engine\/candidate\.json\): /u)
    }
  })

  it('PROJECT_STATE_INVALID: a candidate.json that records other weights than candidate.bin', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const weights = join(dir, '.gpu-engine/candidate.bin')
    const other = await readFile(join(dir, '.gpu-engine/checkpoints/seed-1-last.bin'))
    await writeFile(weights, Buffer.concat([await readFile(weights), Buffer.from([0])]))
    for (const bytes of [await readFile(weights), other]) {
      await writeFile(weights, bytes)
      for (const args of [['loop', '--fail'], ['promote']]) {
        const { code, err } = await cli(dir, ...args)
        expect(code).toBe(1)
        expect(err).toMatch(
          /^PROJECT_STATE_INVALID \(\.gpu-engine\/candidate\.json\): \.gpu-engine\/candidate\.json records weights [0-9a-f]{64}, \.gpu-engine\/candidate\.bin hashes to [0-9a-f]{64}/u,
        )
      }
    }
  })

  it('reads a candidate.json written before candidates recorded their weights hash', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const path = join(dir, '.gpu-engine/candidate.json')
    const { weights, ...legacy }: Candidate = JSON.parse(await text(dir, '.gpu-engine/candidate.json'))
    expect(weights).toMatch(/^[0-9a-f]{64}$/u)
    await writeFile(path, JSON.stringify(legacy))
    const { code, err } = await cli(dir, 'loop', '--fail')
    expect(err).toBe('')
    expect(code).toBe(0)
  })

  it('compares the candidate data hashes file by file, not by key order', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const path = join(dir, '.gpu-engine/candidate.json')
    const candidate: Candidate = JSON.parse(await text(dir, '.gpu-engine/candidate.json'))
    const two = { 'data/dev/a.jsonl': 'a'.repeat(64), 'data/dev/b.jsonl': 'b'.repeat(64) }
    const data = { ...candidate.data, dev: two }
    expect(staleReason({ ...candidate, data }, candidate.definition, { ...data, dev: reversed(two) })).toBeUndefined()
    expect(
      staleReason({ ...candidate, data }, candidate.definition, {
        ...data,
        dev: { 'data/dev/a.jsonl': 'a'.repeat(64) },
      }),
    ).toMatch(/the dev data changed/u)

    const shuffled = { ...candidate, data: Object.fromEntries(Object.entries(candidate.data).toReversed()) }
    await writeFile(path, JSON.stringify(shuffled))
    const { code, err } = await cli(dir, 'loop', '--fail')
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(lockHashes({})).toEqual({ train: {}, dev: {}, test: {} })
  })

  it('takes a negative seed through loop and promote: one safe-integer rule for the definition, candidate and report', async () => {
    const dir = await copyFixture()
    const source = await text(dir, 'tag.eval.ts')
    expect(source).toContain('seeds: [1]')
    await writeFile(join(dir, 'tag.eval.ts'), source.replace('seeds: [1]', 'seeds: [-1]'))
    expect((await cli(dir, 'loop')).code).toBe(0)
    const promoted = await cli(dir, 'promote')
    expect(promoted.err).toBe('')
    expect(JSON.parse(await text(dir, 'report.json')).train).toMatchObject({ seeds: [-1], chosenSeed: -1 })
    expect(promoted.code).toBe(0)
  })
})
