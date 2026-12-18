// End to end through the CLI: only `promote` reads the test set. Every other command, `promote --verify` included,
// runs on a package whose test files are poison (not JSON) and opens them only through the guard's digest.
import { cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative, sep } from 'node:path'
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { parseReport, renderModelCard, reportText } from '../../src/harness/report.ts'
import tagModel from '../fixtures/project-tag/tag.model.ts'

/** Every open of a file inside a `data/test` folder, with the stack that opened it. */
const { testOpens, record } = vi.hoisted(() => {
  const opens: { path: string; stack: string }[] = []
  return {
    testOpens: opens,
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
  }
})

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

async function copyOf(source: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-sealed-e2e-'))
  temps.push(dir)
  await cp(source, dir, { recursive: true })
  return dir
}

async function cli(dir: string, ...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: dir, print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

async function readJson(path: string): Promise<Record<string, unknown>> {
  const value: unknown = JSON.parse(await readFile(path, 'utf8'))
  if (!isRecord(value)) throw new TypeError(`${path} is not an object`)
  return value
}

async function reads(dir: string): Promise<Record<string, unknown>[]> {
  const text = await readFile(join(dir, 'reads.jsonl'), 'utf8')
  return text
    .split('\n')
    .filter((line) => line !== '')
    .map((line): unknown => JSON.parse(line))
    .filter(isRecord)
}

async function examplesRows(dir: string) {
  return (await reads(dir)).filter((row) => row.kind === 'examples')
}

/** The guard functions on the stack of each test-file open. */
function openers(dir: string): string[] {
  return testOpens.map((open) => {
    expect(relative(dir, open.path).split(sep).join('/')).toBe('data/test/main.jsonl')
    if (open.stack.includes('readSealed')) return 'readSealed'
    if (open.stack.includes('digestSealed')) return 'digestSealed'
    return 'other'
  })
}

/**
 * A promoted package whose test file was then swapped for the poison fixture's, with the lock, the report, the model
 * card and the candidate moved to its hash, as if the poison file had been there all along.
 */
async function poisonPromoted(promoted: string): Promise<string> {
  const dir = await copyOf(promoted)
  const poison = join(fixture, 'poison')
  await writeFile(join(dir, 'data/test/main.jsonl'), await readFile(join(poison, 'data/test/main.jsonl')))
  const poisonLock = await readJson(join(poison, 'data.lock.json'))
  const lock = await readJson(join(dir, 'data.lock.json'))
  await writeFile(join(dir, 'data.lock.json'), JSON.stringify({ ...lock, test: poisonLock.test }))
  const testEntry = isRecord(poisonLock.test) && isRecord(poisonLock.test.files) ? poisonLock.test.files : {}
  const file = testEntry['data/test/main.jsonl']
  const hash = isRecord(file) && typeof file.sha256 === 'string' ? file.sha256 : ''
  expect(hash).toMatch(/^[0-9a-f]{64}$/u)

  const report = parseReport(await readFile(join(dir, 'report.json'), 'utf8'))
  const moved = {
    ...report,
    data: { ...report.data, test: { 'data/test/main.jsonl': { sha256: hash, examples: 16 } } },
  }
  await writeFile(join(dir, 'report.json'), reportText(moved))
  await writeFile(join(dir, 'MODEL_CARD.md'), renderModelCard(moved, null, tagModel))
  const candidatePath = join(dir, '.gpu-engine/candidate.json')
  const candidate = await readJson(candidatePath)
  const data = isRecord(candidate.data) ? candidate.data : {}
  await writeFile(
    candidatePath,
    JSON.stringify({ ...candidate, data: { ...data, test: { 'data/test/main.jsonl': hash } } }),
  )
  return dir
}

let promoted = ''
let poisoned = ''

beforeAll(async () => {
  promoted = await copyOf(fixture)
  // `parity` resolves `webgpu` from the package folder, as a user's package has it as a devDependency.
  await mkdir(join(promoted, 'node_modules'))
  await symlink(join(import.meta.dirname, '../../node_modules/webgpu'), join(promoted, 'node_modules/webgpu'), 'dir')
  expect((await cli(promoted, 'loop')).code).toBe(0)
  expect((await cli(promoted, 'promote')).code).toBe(0)
  poisoned = await poisonPromoted(promoted)
  expect((await readFile(join(poisoned, 'data/test/main.jsonl'), 'utf8')).startsWith('POISON')).toBe(true)
}, 120_000)

beforeEach(() => {
  testOpens.length = 0
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

/** Every command but `promote`. Each must pass on a package. */
const others: string[][] = [
  ['loop', '--log', 'poison'],
  ['promote', '--verify'],
  ['doctor'],
  ['inspect', 'Marta baked 2 loaves'],
  ['parity'],
]

describe('DATA_TEST_READ: only promote reads the test set, end to end through the CLI', () => {
  it.each(others)(
    '%j runs on the poison test set, decodes none of it and opens it only through the digest',
    async (...argv) => {
      const dir = await copyOf(poisoned)
      testOpens.length = 0
      const before = (await examplesRows(dir)).length
      const { code, out, err } = await cli(dir, ...argv)
      expect(err).toBe('')
      expect(code).toBe(0)
      expect(`${out}\n${err}`).not.toMatch(/POISON|DATA_ROW_INVALID/u)
      expect(openers(dir).filter((opener) => opener !== 'digestSealed')).toEqual([])
      expect(await examplesRows(dir)).toHaveLength(before)
    },
  )

  it('`promote` is the one command that reads it: on the poison set it fails to parse, prints no row and counts the read', async () => {
    const dir = await copyOf(poisoned)
    testOpens.length = 0
    const before = (await examplesRows(dir)).length
    const { code, out, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toContain(
      'DATA_ROW_INVALID (data/test/main.jsonl:1): data/test/main.jsonl:1 is not a JSON { input, gold } row',
    )
    expect(`${out}\n${err}`).not.toMatch(/POISON/u)
    expect(openers(dir)).toContain('readSealed')
    expect(openers(dir).filter((opener) => opener === 'other')).toEqual([])
    const rows = await examplesRows(dir)
    expect(rows).toHaveLength(before + 1)
    expect(rows.at(-1)).toMatchObject({ command: 'promote', examples: 0, outcome: 'failed' })
  })

  it('on the real test set, `promote` opens it through readSealed and every other command through the digest only', async () => {
    const opened: Record<string, string[]> = {}
    for (const argv of [...others, ['promote']]) {
      const dir = await copyOf(promoted)
      testOpens.length = 0
      await cli(dir, ...argv)
      opened[argv.join(' ')] = [...new Set(openers(dir))]
    }
    expect(opened).toEqual({
      'loop --log poison': ['digestSealed'],
      'promote --verify': ['digestSealed'],
      doctor: ['digestSealed'],
      'inspect Marta baked 2 loaves': [],
      parity: [],
      promote: ['digestSealed', 'readSealed'],
    })
  }, 60_000)
})
