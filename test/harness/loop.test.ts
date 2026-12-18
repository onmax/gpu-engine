import { createHash } from 'node:crypto'
import { cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative, sep } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { readCandidate } from '../../src/harness/loop.ts'

/**
 * Every open of a file inside a `data/test` folder, with the stack that opened it, and whether to simulate a partial write of candidate metadata.
 */
const { testOpens, record, failWrite } = vi.hoisted(() => {
  const opens: { path: string; stack: string }[] = []
  return {
    testOpens: opens,
    failWrite: { candidate: false },
    record: (path: unknown) => {
      if (String(path).split(/[\\/]/u).join('/').includes('/data/test/')) {
        opens.push({ path: String(path), stack: new Error('open').stack ?? '' })
      }
    },
  }
})

vi.mock('node:fs/promises', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:fs/promises')>()
  return {
    ...actual,
    readFile: ((path: Parameters<typeof actual.readFile>[0], ...rest: unknown[]) => {
      record(path)
      return Reflect.apply(actual.readFile, undefined, [path, ...rest])
    }) as typeof actual.readFile,
    open: ((path: Parameters<typeof actual.open>[0], ...rest: unknown[]) => {
      record(path)
      return Reflect.apply(actual.open, undefined, [path, ...rest])
    }) as typeof actual.open,
    writeFile: (async (path: Parameters<typeof actual.writeFile>[0], ...rest: unknown[]) => {
      const [data] = rest
      if (failWrite.candidate && typeof data === 'string' && data.includes('"devBySeed":')) {
        await actual.writeFile(path, data.slice(0, 1))
        throw Object.assign(new Error('ENOSPC: incomplete metadata write'), { code: 'ENOSPC' })
      }
      return Reflect.apply(actual.writeFile, undefined, [path, ...rest])
    }) as typeof actual.writeFile,
  }
})

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

/** A copy of the fixture, so tries, reads and the candidate never touch the committed files. */
async function copyFixture(child = ''): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-loop-'))
  temps.push(dir)
  await cp(fixture, dir, { recursive: true })
  return join(dir, child)
}

async function cli(dir: string, ...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: dir, print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

async function jsonLines(path: string): Promise<Record<string, unknown>[]> {
  let text = ''
  try {
    text = await readFile(path, 'utf8')
  } catch {
    return []
  }
  return text
    .split('\n')
    .filter((line) => line !== '')
    .map((line): unknown => JSON.parse(line))
    .filter(isRecord)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function deepKeys(value: unknown): string[] {
  if (Array.isArray(value)) return value.flatMap(deepKeys)
  if (typeof value !== 'object' || value === null) return []
  return Object.entries(value).flatMap(([key, item]) => [key, ...deepKeys(item)])
}

beforeEach(() => {
  testOpens.length = 0
  failWrite.candidate = false
})

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gpu-engine loop', () => {
  it('trains in under 60 s, prints the dev table and the gate, writes the candidate and appends exactly one try', async () => {
    const dir = await copyFixture()
    const started = performance.now()
    const { code, out, err } = await cli(dir, 'loop', '--log', 'check', '--status', 'kept')
    expect(performance.now() - started).toBeLessThan(60_000)
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(out).toMatch(/^dev +main \(16\)$/mu)
    expect(out).toMatch(/^model +\d\.\d{3}$/mu)
    expect(out).toMatch(/^baseline rules +1\.000$/mu)
    expect(out).toMatch(/^oracle +1\.000$/mu)
    expect(out).toContain('pass  floor dev main: model ')
    expect(out).toContain('nothing promoted yet (noise 0.050, seed spread 0.000)')
    expect(out).toMatch(/^pass {2}budget bytes: weights \d+ Brotli bytes <= budgets\.brotliBytes 4000$/mu)
    expect(out).toContain('pass  data: 3 files match data.lock.json')
    // One progress line per finished seed, before the dev table.
    const progress = out.split('\n').filter((line) => line.startsWith('train: seed '))
    expect(progress).toHaveLength(1)
    expect(progress[0]).toMatch(
      /^train: seed 1 done \(1\/1\), best dev \d\.\d{3} at epoch \d+, \d+ steps, \d+\.\d s, stopped by (epochs|budget)$/u,
    )
    expect(out.indexOf('train: seed 1 done')).toBeLessThan(out.search(/^dev +main/mu))

    const tries = await jsonLines(join(dir, 'tries.jsonl'))
    expect(tries).toHaveLength(1)
    const [row] = tries
    expect(deepKeys(row).filter((key) => /test/iu.test(key))).toEqual([])
    expect(row).toMatchObject({ commit: 'none', idea: 'check', status: 'kept', seeds: [1], devSpread: 0, gate: 'pass' })

    const candidate: unknown = JSON.parse(await readFile(join(dir, '.gpu-engine/candidate.json'), 'utf8'))
    expect(candidate).toMatchObject({ seed: 1, devScore: row?.devScore, definition: row?.definition })
    for (const file of ['candidate.bin', 'checkpoints/seed-1-best.bin', 'checkpoints/seed-1-last.bin']) {
      expect((await readFile(join(dir, '.gpu-engine', file))).byteLength).toBeGreaterThan(0)
    }

    const second = await cli(dir, 'loop')
    expect(second.code).toBe(0)
    expect(await jsonLines(join(dir, 'tries.jsonl'))).toHaveLength(2)
  })

  it('exits 1 with DEFINE_TRAIN_INVALID, never an uncoded RangeError, for options that cannot train', async () => {
    const dir = await copyFixture()
    const evalFile = join(dir, 'tag.eval.ts')
    await writeFile(evalFile, (await readFile(evalFile, 'utf8')).replace('epochs: 30,', 'epochs: 0,'))
    const { code, err } = await cli(dir, 'loop')
    expect(code).toBe(1)
    expect(err).toContain('DEFINE_TRAIN_INVALID: train.epochs is 0, expected a positive integer')
    expect(err).not.toContain('RangeError')
    expect(await jsonLines(join(dir, 'tries.jsonl'))).toEqual([])
  })

  it('exits 1 with TRAIN_DIVERGED when no checkpoint of a seed has finite weights', async () => {
    const dir = await copyFixture()
    const evalFile = join(dir, 'tag.eval.ts')
    await writeFile(evalFile, (await readFile(evalFile, 'utf8')).replace('learningRate: 0.02,', 'learningRate: 3e38,'))
    const { code, err } = await cli(dir, 'loop')
    expect(code).toBe(1)
    expect(err).toMatch(/TRAIN_DIVERGED: seed 1: the loss stopped being finite at step \d+/u)
    expect(await jsonLines(join(dir, 'tries.jsonl'))).toEqual([])
  })

  it('DATA_TEST_READ: never reads the poison test set; the only opens of a test file are the guard digest', async () => {
    const dir = await copyFixture('poison')
    const { code, err } = await cli(dir, 'loop', '--log', 'poison')
    expect(err).toBe('')
    expect(code).toBe(0)
    const reads = await jsonLines(join(dir, 'reads.jsonl'))
    expect(reads.map((row) => [row.kind, row.command, row.outcome])).toEqual([['digest', 'loop', 'ok']])
    expect(testOpens.length).toBeGreaterThan(0)
    for (const open of testOpens) {
      expect(relative(dir, open.path).split(sep).join('/')).toBe('data/test/main.jsonl')
      expect(open.stack).toContain('digestSealed')
    }
    const written = [
      await readFile(join(dir, 'tries.jsonl'), 'utf8'),
      await readFile(join(dir, '.gpu-engine/candidate.json'), 'utf8'),
    ].join('\n')
    expect(written).not.toContain('POISON')
  })

  it('exits 1 with GATE_FLOOR_FAILED below the promoted dev floor and still records the try as failed', async () => {
    const dir = await copyFixture()
    const promoted = { at: 'x', commit: 'x', weights: 'x', definition: 'x', dev: { main: 1.1 }, test: { main: 1 } }
    await writeFile(join(dir, 'gate.json'), JSON.stringify({ level: 2, promoted }))
    const { code, out } = await cli(dir, 'loop')
    expect(code).toBe(1)
    expect(out).toMatch(/^FAIL {2}floor dev main: model .* \[GATE_FLOOR_FAILED\]$/mu)
    expect((await jsonLines(join(dir, 'tries.jsonl'))).map((row) => row.gate)).toEqual(['fail'])
  })

  it('DATA_TEST_READ: stops before training when the level 1 scan finds a reference to the test folder', async () => {
    const dir = await copyFixture()
    await writeFile(join(dir, 'peek.ts'), "export const path = 'data/test/main.jsonl'\n")
    const { code, err } = await cli(dir, 'loop')
    expect(code).toBe(1)
    expect(err).toContain('DATA_TEST_READ (peek.ts:1)')
    expect(await jsonLines(join(dir, 'tries.jsonl'))).toEqual([])
  })

  it('stops before training on a data diagnostic', async () => {
    const dir = await copyFixture()
    const devFile = join(dir, 'data/dev/main.jsonl')
    await writeFile(devFile, `${await readFile(devFile, 'utf8')}\n`.replace('Ingrid', 'Ingrid '))
    const { code, err } = await cli(dir, 'loop')
    expect(code).toBe(1)
    expect(err).toContain('DATA_HASH_CHANGED')
    expect(await jsonLines(join(dir, 'tries.jsonl'))).toEqual([])
  })
})

describe('the candidate in .gpu-engine/', () => {
  it('a loop that fails to write candidate.json leaves no candidate, never old metadata beside new weights', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    // A candidate written before candidates recorded their weights hash, so only the write order protects it.
    const file = join(dir, '.gpu-engine/candidate.json')
    const legacy: unknown = JSON.parse(await readFile(file, 'utf8'))
    const { weights: _weights, ...withoutWeights } = isRecord(legacy) ? legacy : {}
    await writeFile(file, JSON.stringify(withoutWeights))
    expect((await cli(dir, 'loop', '--fail')).code).toBe(0)

    failWrite.candidate = true
    const failed = await cli(dir, 'loop')
    expect(failed.code).toBe(1)
    expect(failed.err).toContain('ENOSPC')
    expect((await readFile(join(dir, '.gpu-engine/candidate.bin'))).byteLength).toBeGreaterThan(0)
    for (const args of [['loop', '--fail'], ['promote']]) {
      const { code, err } = await cli(dir, ...args)
      expect(code).toBe(1)
      expect(err).toContain('PROMOTE_CANDIDATE_MISSING')
    }

    failWrite.candidate = false
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { candidate, bytes } = await readCandidate({ dir })
    expect(candidate.weights).toBe(createHash('sha256').update(bytes).digest('hex'))
  })
})

describe('gpu-engine loop --fail', () => {
  it('lists the dev misses of the candidate, trains nothing and appends no try', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { code, out } = await cli(dir, 'loop', '--fail', '--set', 'main')
    expect(code).toBe(0)
    expect(out).toMatch(/^\d+ dev miss(es)?$/mu)
    for (const line of out.split('\n').slice(0, -1)) expect(line).toMatch(/^dev main row \d+: input ".*" expected /u)
    expect(await jsonLines(join(dir, 'tries.jsonl'))).toHaveLength(1)
  })

  it('needs a candidate and a dev set that exists', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop', '--fail')).err).toContain('PROMOTE_CANDIDATE_MISSING')
    expect((await cli(dir, 'loop')).code).toBe(0)
    expect((await cli(dir, 'loop', '--fail', '--set', 'nope')).err).toContain('CLI_FLAG_INVALID: --set nope')
  })

  it('refuses a stale candidate', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const file = join(dir, '.gpu-engine/candidate.json')
    const candidate: unknown = JSON.parse(await readFile(file, 'utf8'))
    expect(isRecord(candidate)).toBe(true)
    await writeFile(file, JSON.stringify({ ...(isRecord(candidate) ? candidate : {}), definition: 'other' }))
    const { code, err } = await cli(dir, 'loop', '--fail')
    expect(code).toBe(1)
    expect(err).toContain('PROMOTE_CANDIDATE_STALE')
  })
})

describe('gpu-engine loop --mark', () => {
  it('marks the last try after its score is known, trains nothing and takes no other loop flag', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop', '--log', 'check')).code).toBe(0)
    expect((await cli(dir, 'loop', '--mark', 'kept', '--log', 'x')).err).toContain(
      'CLI_FLAG_INVALID: --mark takes no other loop flag but --dir; got --log',
    )
    const { code, out } = await cli(dir, 'loop', '--mark', 'kept')
    expect(code).toBe(0)
    expect(out).toMatch(/^try: marked the last try \(.+, dev \d\.\d{3}\) kept$/u)
    const rows = await jsonLines(join(dir, 'tries.jsonl'))
    expect(rows.map((row) => [row.idea, row.status])).toEqual([['check', 'kept']])
    expect((await cli(dir, 'loop', '--mark', 'dropped')).code).toBe(1)
  })

  it('appends and marks after a last row that has no line break, keeping its bytes', async () => {
    const dir = await copyFixture()
    const file = join(dir, 'tries.jsonl')
    expect((await cli(dir, 'loop', '--log', 'first')).code).toBe(0)
    const first = (await readFile(file, 'utf8')).trimEnd()
    await writeFile(file, first)
    const second = await cli(dir, 'loop', '--log', 'second')
    expect(second.err).toBe('')
    expect(second.code).toBe(0)
    expect((await cli(dir, 'loop', '--mark', 'kept')).code).toBe(0)
    expect((await readFile(file, 'utf8')).split('\n')[0]).toBe(first)
    const rows = await jsonLines(file)
    expect(rows.map((row) => [row.idea, row.status])).toEqual([
      ['first', null],
      ['second', 'kept'],
    ])
  })
})
