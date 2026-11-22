import { createHash } from 'node:crypto'
import { cp, mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { claimTestFiles, parseRows, readDataFile, readExamples } from '../../src/harness/io.ts'
import { loadProject } from '../../src/harness/project.ts'
import { digestSealed, fingerprint, inputText, readSealed, scanTestReferences } from '../../src/harness/sealed.ts'
import type { CommandContext, CommandName, Project } from '../../src/types.ts'

const repo = join(import.meta.dirname, '../..')
const fixture = join(repo, 'test/fixtures/project-tag')
const temps: string[] = []

/** A copy of a fixture package, so reads.jsonl and planted files never touch the committed fixture. */
async function copyFixture(source = fixture): Promise<Project> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-sealed-'))
  temps.push(dir)
  // The poison fixture re-exports its parent's files, so copy the parent and point at the child.
  await cp(fixture, dir, { recursive: true })
  return loadProject(join(dir, relative(fixture, source)))
}

function context(command: CommandName, flags: CommandContext['flags'] = {}): CommandContext {
  return { command, dir: '.', positionals: [], flags, print: () => {}, printError: () => {} }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

async function readsLog(project: Project): Promise<Record<string, unknown>[]> {
  let text = ''
  try {
    text = await readFile(join(project.dir, 'reads.jsonl'), 'utf8')
  } catch {
    return []
  }
  return text
    .split('\n')
    .filter((line) => line !== '')
    .map((line): unknown => JSON.parse(line))
    .filter(isRecord)
}

async function testInputs(): Promise<string[]> {
  const text = await readFile(join(fixture, 'data/test/main.jsonl'), 'utf8')
  return parseRows('main.jsonl', text).map((example) => inputText(example.input))
}

async function sourceFiles(dir: string): Promise<string[]> {
  const entries = await readdir(dir, { withFileTypes: true, recursive: true })
  return entries
    .filter((entry) => entry.isFile() && entry.name.endsWith('.ts'))
    .map((entry) => relative(repo, join(entry.parentPath, entry.name)))
}

/** Source files under src/ that call `name(`, leaving out its definition. */
async function callers(name: string): Promise<string[]> {
  const files: string[] = []
  for (const file of await sourceFiles(join(repo, 'src'))) {
    const text = (await readFile(join(repo, file), 'utf8')).replaceAll(`function ${name}(`, '')
    if (text.includes(`${name}(`)) files.push(file)
  }
  return files
}

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('DATA_TEST_READ: only promote reads the test set', () => {
  it.each(['new', 'loop', 'parity', 'inspect', 'doctor'] as const)('refuses a read from `%s`', async (command) => {
    const project = await copyFixture()
    const read = readSealed(context(command), project)
    await expect(read).rejects.toThrow(GpuEngineError)
    await expect(readSealed(context(command), project)).rejects.toThrow(
      `DATA_TEST_READ: \`${command}\` asked to read the test set`,
    )
    expect(await readsLog(project)).toEqual([])
  })

  it.each(['verify', 'seal'])('refuses a read from `promote --%s`, which reads no test data', async (flag) => {
    const project = await copyFixture()
    await expect(readSealed(context('promote', { [flag]: true }), project)).rejects.toThrow(
      `DATA_TEST_READ: \`promote --${flag}\` asked to read the test set`,
    )
    expect(await readsLog(project)).toEqual([])
  })

  it('lets `promote` read the examples of each named set', async () => {
    const project = await copyFixture()
    const sets = await readSealed(context('promote'), project)
    expect(Object.keys(sets)).toEqual(['main'])
    expect(sets.main?.map((example) => inputText(example.input))).toEqual(await testInputs())
  })

  it('refuses the test folder in io.ts, also through `..` and symbolic links', async () => {
    const project = await copyFixture()
    await symlink(join(project.dir, 'data/test'), join(project.dir, 'data/train/linked'))
    await symlink(join(project.dir, 'data/test/main.jsonl'), join(project.dir, 'data/dev/linked.jsonl'))
    for (const path of [
      'data/test/main.jsonl',
      'data/train/../test/main.jsonl',
      './data//test/main.jsonl',
      'data/train/linked/main.jsonl',
      'data/dev/linked.jsonl',
      join(project.dir, 'data/test/main.jsonl'),
    ]) {
      await expect(readDataFile(project, path), path).rejects.toThrow('DATA_TEST_READ: refused to open')
      await expect(readExamples(project, path), path).rejects.toThrow('DATA_TEST_READ')
    }
    expect(await readExamples(project, 'data/dev/main.jsonl')).toHaveLength(16)
  })

  it('keeps the test folder handle with the guard: a second claim throws', () => {
    expect(() => claimTestFiles()).toThrow('DATA_TEST_READ: the test folder handle is already held by the guard')
  })
})

describe('DATA_TEST_READ: reads are counted in reads.jsonl', () => {
  it('appends one `examples` row per read with the row shape { at, kind, command, commit, files, examples, outcome }', async () => {
    const project = await copyFixture()
    await readSealed(context('promote'), project)
    await readSealed(context('promote'), project)
    const rows = await readsLog(project)
    expect(rows).toHaveLength(2)
    for (const row of rows) {
      expect(Object.keys(row)).toEqual(['at', 'kind', 'command', 'commit', 'files', 'examples', 'outcome'])
      expect(row).toMatchObject({
        kind: 'examples',
        command: 'promote',
        commit: 'none',
        files: ['data/test/main.jsonl'],
        examples: 16,
        outcome: 'ok',
      })
      expect(new Date(String(row.at)).toISOString()).toBe(row.at)
    }
  })

  it('logs a `digest` row for a digest, which is not a read', async () => {
    const project = await copyFixture()
    await digestSealed(context('loop'), project)
    expect(await readsLog(project)).toEqual([
      expect.objectContaining({ kind: 'digest', command: 'loop', files: ['data/test/main.jsonl'], examples: 16 }),
    ])
  })
})

describe('DATA_TEST_READ: a digest returns hashes, counts and fingerprints, never text', () => {
  it('returns the file hashes, row counts and fingerprints, and none of the test text', async () => {
    const project = await copyFixture()
    const digest = await digestSealed(context('doctor'), project)
    const bytes = await readFile(join(fixture, 'data/test/main.jsonl'))
    expect(digest.files).toEqual({ 'data/test/main.jsonl': createHash('sha256').update(bytes).digest('hex') })
    expect(digest.examples).toEqual({ 'data/test/main.jsonl': 16 })
    expect(digest.invalid).toEqual({ 'data/test/main.jsonl': 0 })
    const inputs = await testInputs()
    expect(digest.fingerprints.inputs).toEqual([...new Set(inputs.map(fingerprint))].toSorted())
    expect(digest.fingerprints.groups).toEqual([fingerprint('held-kitchen'), fingerprint('held-river')].toSorted())
    expect(digest.fingerprints.vocabulary).toContain(fingerprint('Marta'))
    const serialized = JSON.stringify(digest).toLowerCase()
    const words = new Set(inputs.flatMap((input) => input.toLowerCase().split(' ')).filter((word) => word.length > 3))
    for (const word of [...words, 'held-kitchen', 'number', 'other']) expect(serialized).not.toContain(word)
  })

  it('fingerprints ignore case and whitespace, so overlap checks see variants', () => {
    expect(fingerprint('Marta  baked\t2 loaves ')).toBe(fingerprint('marta baked 2 loaves'))
    expect(fingerprint('marta baked 2 loaves')).toMatch(/^[0-9a-f]{16}$/u)
    expect(fingerprint('marta baked 3 loaves')).not.toBe(fingerprint('marta baked 2 loaves'))
  })
})

describe('DATA_TEST_READ: the poison fixture, whose test files are not JSON', () => {
  it('digests without decoding, so every command but promote can run', async () => {
    const project = await copyFixture(join(fixture, 'poison'))
    const digest = await digestSealed(context('loop'), project)
    expect(digest.examples).toEqual({ 'data/test/main.jsonl': 16 })
    expect(digest.invalid).toEqual({ 'data/test/main.jsonl': 16 })
    expect(digest.fingerprints).toEqual({ inputs: [], groups: [], vocabulary: [] })
  })

  it('fails to parse only in promote, names the file and line but not the row, and still counts the read', async () => {
    const project = await copyFixture(join(fixture, 'poison'))
    const error: unknown = await readSealed(context('promote'), project).catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(GpuEngineError)
    expect(String(error)).toContain('DATA_ROW_INVALID: data/test/main.jsonl:1 is not a JSON { input, gold } row')
    expect(String(error)).not.toMatch(/POISON/iu)
    expect(await readsLog(project)).toEqual([
      expect.objectContaining({ kind: 'examples', command: 'promote', examples: 0, outcome: 'failed' }),
    ])
  })
})

describe('DATA_TEST_READ: the level 1 scan', () => {
  it('accepts the sealed(...) call in the eval file and finds nothing in the fixture', async () => {
    expect(await scanTestReferences(fixture)).toEqual([])
  })

  it('flags a planted reference to the test folder with file and line', async () => {
    const project = await copyFixture()
    await mkdir(join(project.dir, 'src'))
    const planted = ["import { readFileSync } from 'node:fs'", '', "readFileSync('data/test/main.jsonl', 'utf8')", '']
    await writeFile(join(project.dir, 'src/peek.ts'), planted.join('\n'))
    const found = await scanTestReferences(project.dir)
    expect(found).toHaveLength(1)
    expect(found[0]).toMatchObject({
      code: 'DATA_TEST_READ',
      file: 'src/peek.ts',
      line: 3,
      message: 'src/peek.ts:3 names the test folder',
    })
  })

  it.each([
    ['a Windows path', 'scripts/a.mjs', "const p = 'data\\\\test\\\\main.jsonl'"],
    ['joined segments', 'scripts/b.js', "const p = join('data', 'test', 'main.jsonl')"],
    ['another case', 'src/c.ts', 'const p = `Data/Test/`'],
    ['a sealed call outside an eval file', 'src/d.ts', "sealed('data/test/*.jsonl')"],
    ['a second reference in the eval file', 'tag.eval.ts', "const peek = 'data/test/main.jsonl'"],
  ])('flags %s', async (_name, file, line) => {
    const project = await copyFixture()
    await mkdir(join(project.dir, file, '..'), { recursive: true })
    await writeFile(join(project.dir, file), `${line}\n`, { flag: 'a' })
    const found = await scanTestReferences(project.dir)
    expect(found.map((entry) => entry.file)).toEqual([file])
  })

  it('skips node_modules and does not match longer names', async () => {
    const project = await copyFixture()
    await mkdir(join(project.dir, 'node_modules/x'), { recursive: true })
    await writeFile(join(project.dir, 'node_modules/x/index.js'), "'data/test/main.jsonl'\n")
    await writeFile(join(project.dir, 'other.ts'), "const a = 'data/tests/'\nconst b = 'metadata/test'\n")
    expect(await scanTestReferences(project.dir)).toEqual([])
  })
})

describe('DATA_TEST_READ: source scan', () => {
  it('readSealed( is called only from promote.ts and seal.ts', async () => {
    const allowed = new Set(['src/harness/promote.ts', 'src/harness/seal.ts'])
    expect((await callers('readSealed')).filter((file) => !allowed.has(file))).toEqual([])
  })

  it('the guard reads nothing from the eval definition but the test set path, so it can call no user function', async () => {
    const text = await readFile(join(repo, 'src/harness/sealed.ts'), 'utf8')
    expect([...text.matchAll(/\bevaluation\b[\w.?[\]'"]*/gu)].map(([used]) => used)).toEqual([
      'evaluation.sets.test.path',
      'evaluation.sets.test.path',
    ])
  })

  it('claimTestFiles( is called only from sealed.ts', async () => {
    expect(await callers('claimTestFiles')).toEqual(['src/harness/sealed.ts'])
  })
})
