import { createHash } from 'node:crypto'
import { cp, mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { claimTestFiles, parseRows, readDataFile, readExamples } from '../../src/harness/io.ts'
import { cleanCommitted } from '../../src/harness/outputs.ts'
import { loadProject } from '../../src/harness/project.ts'
import {
  digestSealed,
  fingerprint,
  inputText,
  normalize,
  readSealed,
  SCAN_MIN_LENGTH,
  scanTestReferences,
  testInputScanner,
} from '../../src/harness/sealed.ts'
import type { CommandContext, CommandName, Example, Project } from '../../src/types.ts'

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

const naiveLiteral = /"(?:[^"\\\n]|\\.)*"/uy

function naiveDecodedTexts(text: string): string[] {
  const found = [text]
  for (let quote = text.indexOf('"'); quote !== -1; quote = text.indexOf('"', quote + 1)) {
    naiveLiteral.lastIndex = quote
    const literal = naiveLiteral.exec(text)?.[0]
    if (literal === undefined || !literal.includes('\\')) continue
    let value: unknown
    try {
      value = JSON.parse(literal)
    } catch {
      continue
    }
    if (typeof value === 'string') found.push(...naiveDecodedTexts(value))
  }
  return found
}

function naiveScanner(sets: Readonly<Record<string, readonly Example[]>>): (texts: readonly string[]) => number {
  const inputs = new Set<string>()
  for (const examples of Object.values(sets)) {
    for (const example of examples) {
      const text = normalize(inputText(example.input))
      if (text.length >= SCAN_MIN_LENGTH) inputs.add(text)
    }
  }
  return (texts) => {
    const haystacks = texts.flatMap(naiveDecodedTexts).map(normalize)
    let found = 0
    for (const input of inputs) if (haystacks.some((haystack) => haystack.includes(input))) found++
    return found
  }
}

function createPrng(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) | 0
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state)
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4_294_967_296
  }
}

describe('testInputScanner: exact parity with naive includes reference', () => {
  it('handles empty sets, inputs below SCAN_MIN_LENGTH, and exact 8-char boundaries', () => {
    const empty = testInputScanner({ main: [{ input: '1234567', gold: [] }] })
    expect(empty(['1234567', '12345678'])).toBe(0)

    const exact = testInputScanner({
      main: [
        { input: '1234567', gold: [] },
        { input: 'abcdefgh', gold: [] },
        { input: 'zyxwvuts', gold: [] },
      ],
    })
    expect(exact([])).toBe(0)
    expect(exact(['abcdefg'])).toBe(0)
    expect(exact(['abcdefgh'])).toBe(1)
    expect(exact(['xabcdefgh'])).toBe(1)
    expect(exact(['abcdefghx'])).toBe(1)
    expect(exact(['prefix zyxwvuts'])).toBe(1)
    expect(exact(['abcdefgh and zyxwvuts and abcdefgh'])).toBe(2)
    expect(exact(['nothing here'])).toBe(0)
  })

  it('matches JSON escapes, unicode escapes, stray quotes, backslashes and surrogate pairs', () => {
    const inputs = [
      'she said "hello"\nworld',
      'tab\there and \\slash\\',
      'Alpha beta gamma',
      'emoji 😀🎉🚀✨ end',
      'a"b\nc"d\\e',
    ]
    const sets = { main: inputs.map((input): Example => ({ input, gold: [] })) }
    const scan = testInputScanner(sets)
    const naive = naiveScanner(sets)

    const cases: readonly string[][] = [
      [JSON.stringify({ note: inputs[0] })],
      [JSON.stringify({ nested: JSON.stringify({ note: inputs[0] }) })],
      [JSON.stringify({ note: inputs[1] })],
      ['{"msg":"\\u0041lpha\\u0020beta\\u0020gamma"}'],
      ['{"bad":"\\x","ok":"\\u0041lpha\\u0020beta\\u0020gamma"}'],
      ['5" stray quote before {"emoji":"emoji \\ud83d\\ude00\\ud83c\\udf89\\ud83d\\ude80\\u2728 end"}'],
      ['plain text with \\ backslash and no quotes at all'],
      ['"bad\\x"prefix"she said \\"hello\\"\\nworld"'],
      ['"a\\\\"b\\nc" and ' + JSON.stringify(inputs[4])],
      [JSON.stringify(inputs[0]), JSON.stringify(inputs[1]), JSON.stringify(inputs[3])],
      ['"just plain quotes" "with no escapes" "anywhere here"'],
    ]

    for (const texts of cases) {
      expect(scan(texts), JSON.stringify(texts)).toBe(naive(texts))
    }
    expect(scan(['{"msg":"\\u0041lpha\\u0020beta\\u0020gamma"}'])).toBe(1)
    expect(
      scan(['5" stray quote before {"emoji":"emoji \\ud83d\\ude00\\ud83c\\udf89\\ud83d\\ude80\\u2728 end"}']),
    ).toBe(1)
    expect(scan([JSON.stringify(inputs[4])])).toBe(1)
  })

  it('handles shared 8-char prefixes and repeated hits across calls', () => {
    const sets = {
      main: [
        { input: 'the harbor lantern one', gold: [] },
        { input: 'the harbor lantern two', gold: [] },
        { input: 'the harbor lantern three', gold: [] },
        { input: 'the harbor lantern one', gold: [] },
      ],
    }
    const scan = testInputScanner(sets)
    expect(scan(['the harbor lantern'])).toBe(0)
    expect(scan(['the harbor lantern one and the harbor lantern one'])).toBe(1)
    expect(scan(['the harbor lantern two'])).toBe(1)
    expect(scan(['the harbor lantern one, the harbor lantern two, the harbor lantern three'])).toBe(3)
    expect(scan(['clean line afterwards'])).toBe(0)
  })

  it('fuzz-matches the naive includes reference over 2,000 randomized inputs and haystacks', () => {
    const rng = createPrng(20_261_226)
    const alphabet = ['a', 'b', 'c', 'A', 'B', ' ', '\t', '\n', '"', '\\', '0', '1', 'é', '😀', '🚀', '{', '}', ':']
    const randomString = (minLen: number, maxLen: number): string => {
      const length = minLen + Math.floor(rng() * (maxLen - minLen + 1))
      let out = ''
      for (let i = 0; i < length; i++) out += alphabet[Math.floor(rng() * alphabet.length)] ?? 'a'
      return out
    }

    const rawInputs: string[] = [
      'the same prefix alpha',
      'the same prefix beta',
      'the same prefix gamma',
      '12345678',
      '😀🎉🚀✨',
      'quote"and\\slash\nline',
    ]
    for (let i = 0; i < 60; i++) rawInputs.push(randomString(5, 24))
    const sets: Record<string, Example[]> = {
      a: rawInputs.slice(0, 35).map((input) => ({ input, gold: [] })),
      b: rawInputs.slice(35).map((input) => ({ input: { text: input }, gold: [] })),
    }
    const scan = testInputScanner(sets)
    const naive = naiveScanner(sets)

    const escapeUnicode = (value: string): string => {
      let out = ''
      for (const ch of value) {
        const code = ch.charCodeAt(0)
        if (ch.length === 1 && rng() < 0.35 && code < 128) out += `\\u${code.toString(16).padStart(4, '0')}`
        else out += JSON.stringify(ch).slice(1, -1)
      }
      return out
    }

    for (let trial = 0; trial < 2_000; trial++) {
      const count = Math.floor(rng() * 3) + 1
      const texts: string[] = []
      for (let k = 0; k < count; k++) {
        let piece = randomString(0, 40)
        if (rng() < 0.5) {
          const picked = rawInputs[Math.floor(rng() * rawInputs.length)] ?? ''
          const mode = Math.floor(rng() * 6)
          let injected: string
          if (mode === 0) injected = picked
          else if (mode === 1) injected = JSON.stringify(picked)
          else if (mode === 2) injected = JSON.stringify({ nested: JSON.stringify(picked) })
          else if (mode === 3) injected = `"${escapeUnicode(picked)}"`
          else if (mode === 4) injected = `5" stray ${JSON.stringify(picked)} "bad\\x"`
          else injected = picked.toUpperCase().replaceAll(' ', '  \t ')
          piece = `${piece}${injected}${randomString(0, 20)}`
        }
        texts.push(piece)
      }
      expect(scan(texts), `trial ${trial}`).toBe(naive(texts))
    }
  })

  it('cleanCommitted filters leaky JSONL lines (plain and JSON-escaped) while preserving clean lines', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-clean-'))
    temps.push(dir)
    const testPath = 'data/test/main.jsonl'
    const inputs = ['canary harbor lantern alpha', 'canary "quoted"\nnewline bravo', 'canary \\backslash\\ charlie']
    const scan = testInputScanner({ main: inputs.map((input): Example => ({ input, gold: [] })) })
    const cleanLines = Array.from({ length: 40 }, (_, index) =>
      JSON.stringify({ try: index, idea: `clean run ${index} mentioning ${testPath}` }),
    )
    const leakyLines = [
      JSON.stringify({ try: 100, idea: `leaked ${inputs[0]}` }),
      JSON.stringify({ try: 101, idea: `leaked ${inputs[1]}` }),
      JSON.stringify({ try: 102, idea: `leaked ${inputs[2]}` }),
    ]
    const mixed = [
      ...cleanLines.slice(0, 10),
      leakyLines[0],
      ...cleanLines.slice(10, 25),
      leakyLines[1],
      ...cleanLines.slice(25),
      leakyLines[2],
    ]
    await writeFile(join(dir, 'tries.jsonl'), `${mixed.join('\n')}\n`)
    await mkdir(join(dir, 'weights'), { recursive: true })
    await writeFile(join(dir, 'weights/notes.txt'), `leaked ${inputs[0]}`)
    await writeFile(join(dir, 'report.json'), '{"ok":true}\n')

    const cleaned = await cleanCommitted(dir, scan, [testPath])
    expect(cleaned).toEqual({ inputs: 3, files: 2 })
    expect(await readFile(join(dir, 'tries.jsonl'), 'utf8')).toBe(`${cleanLines.join('\n')}\n`)
    expect(await readFile(join(dir, 'report.json'), 'utf8')).toBe('{"ok":true}\n')
    await expect(readFile(join(dir, 'weights/notes.txt'))).rejects.toThrow()
    expect(await cleanCommitted(dir, scan, [testPath])).toEqual({ inputs: 0, files: 0 })
  })
})
