import { cp, mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { checkData, runDataStep } from '../../src/harness/dataset.ts'
import { parseRows } from '../../src/harness/io.ts'
import { loadProject } from '../../src/harness/project.ts'
import { digestSealed, inputText } from '../../src/harness/sealed.ts'
import type { CommandContext, CommandName } from '../../src/types.ts'

/**
 * Every call of a function the user's eval file supplies (metric, decode, baselines, generators, any hook), with its
 * path in the definition and its arguments as JSON. The loaded project is rebuilt with each function wrapped.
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

/** A copy of the valid fixture, whose test rows all parse, so a leak would reach user code as real examples. */
async function copyFixture(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-callbacks-'))
  temps.push(dir)
  await cp(fixture, dir, { recursive: true })
  return dir
}

function context(command: CommandName, flags: CommandContext['flags'] = {}): CommandContext {
  return { command, dir: '.', positionals: [], flags, print: () => {}, printError: () => {} }
}

async function cli(dir: string, ...argv: string[]) {
  const err: string[] = []
  const code = await main(argv, { cwd: dir, print: () => {}, printError: (line) => err.push(line) })
  return { code, err: err.join('\n') }
}

async function inputs(set: string): Promise<string[]> {
  const file = `data/${set}/main.jsonl`
  return parseRows(file, await readFile(join(fixture, file), 'utf8')).map((example) => inputText(example.input))
}

/** What only a test row holds: each test input, and each word of a test input that no train or dev input has. */
async function testOnly(): Promise<string[]> {
  const seen = new Set([...(await inputs('train')), ...(await inputs('dev'))].flatMap((input) => input.split(' ')))
  const test = await inputs('test')
  const words = new Set(test.flatMap((input) => input.split(' ')).filter((word) => !seen.has(word)))
  return [...test, ...words]
}

function escape(value: string): string {
  return value.replaceAll(/[.*+?^${}()|[\]\\]/gu, '\\$&')
}

let patterns: Promise<readonly { readonly secret: string; readonly pattern: RegExp }[]> | undefined

/** The test-only values that `text` holds as whole words. */
async function testTextIn(text: string): Promise<string[]> {
  patterns ??= testOnly().then((secrets) => {
    expect(secrets.length).toBeGreaterThan(16)
    return secrets.map((secret) => ({
      secret,
      pattern: new RegExp(`(?<![\\p{L}\\p{N}])${escape(secret)}(?![\\p{L}\\p{N}])`, 'u'),
    }))
  })
  return (await patterns).filter(({ pattern }) => pattern.test(text)).map(({ secret }) => secret)
}

/** Asserts that no call of a user function received anything only a test row holds. */
async function expectNoTestRowInCallbacks(): Promise<void> {
  const leaks: string[] = []
  for (const { path, args } of calls) if ((await testTextIn(args)).length > 0) leaks.push(path)
  expect(leaks).toEqual([])
}

beforeEach(() => {
  calls.length = 0
})

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('DATA_TEST_READ: only promote reads the test set, so no user callback sees a test row', () => {
  it('`loop` hands train and dev rows to the metric, decode and baselines, and no test row to any user function', async () => {
    const dir = await copyFixture()
    const { code, err } = await cli(dir, 'loop', '--log', 'spy')
    expect(err).toBe('')
    expect(code).toBe(0)
    const paths = new Set(calls.map(({ path }) => path))
    for (const path of ['eval.metric', 'eval.decode', 'eval.baselines.rules']) expect(paths).toContain(path)
    await expectNoTestRowInCallbacks()
  })

  it('`loop --fail` hands no test row to any user function', async () => {
    const dir = await copyFixture()
    expect((await cli(dir, 'loop')).code).toBe(0)
    calls.length = 0
    expect((await cli(dir, 'loop', '--fail')).code).toBe(0)
    expect(calls.length).toBeGreaterThan(0)
    await expectNoTestRowInCallbacks()
  })

  it.each(['new', 'loop', 'parity', 'inspect', 'doctor'] as const)(
    'the digest under `%s` holds no test text, and it and the data checks call no user function with a test row',
    async (command) => {
      const project = await loadProject(await copyFixture())
      const digest = await digestSealed(context(command), project)
      expect(digest.fingerprints.vocabulary.length).toBeGreaterThan(0)
      expect(await testTextIn(JSON.stringify(digest))).toEqual([])
      expect(await checkData(context(command), project)).toEqual([])
      await expectNoTestRowInCallbacks()
    },
  )

  it('the data step that records a missing lock calls no user function with a test row', async () => {
    const dir = await copyFixture()
    await rm(join(dir, 'data.lock.json'))
    const step = await runDataStep(context('loop'), await loadProject(dir))
    expect(step.diagnostics).toEqual([])
    expect(step.lock.test?.fingerprints?.vocabulary.length).toBeGreaterThan(0)
    await expectNoTestRowInCallbacks()
  })
})
