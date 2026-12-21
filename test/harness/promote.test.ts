import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { cp, mkdir, mkdtemp, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative, sep } from 'node:path'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vite-plus/test'
import { cli } from './cli.ts'
import { SCAN_MIN_LENGTH, testInputScanner } from '../../src/harness/promote.ts'
import { parseReport, renderModelCard, renderResults } from '../../src/harness/report.ts'
import { inputText, normalize } from '../../src/harness/sealed.ts'
import type { Example } from '../../src/types.ts'
import tagModel from '../fixtures/project-tag/tag.model.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const retrieveFixture = join(import.meta.dirname, '../fixtures/project-retrieve')
const temps: string[] = []

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-promote-'))
  temps.push(dir)
  return dir
}

/** A copy of `source`, so promotions, reads and tampering never touch the committed fixture. */
async function copyOf(source = fixture): Promise<string> {
  const dir = await tempDir()
  await cp(source, dir, { recursive: true })
  return dir
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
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

async function readJson(path: string): Promise<Record<string, unknown>> {
  const value: unknown = JSON.parse(await readFile(path, 'utf8'))
  if (!isRecord(value)) throw new TypeError(`${path} is not an object`)
  return value
}

async function exists(path: string): Promise<boolean> {
  try {
    await readFile(path)
    return true
  } catch {
    return false
  }
}

async function examplesRows(dir: string) {
  return (await jsonLines(join(dir, 'reads.jsonl'))).filter((row) => row.kind === 'examples')
}

/** Every file under `dir` outside `data/` and `node_modules`, as text, keyed by its relative path. */
async function writtenFiles(dir: string): Promise<Map<string, string>> {
  const files = new Map<string, string>()
  for (const entry of await readdir(dir, { withFileTypes: true, recursive: true })) {
    if (!entry.isFile()) continue
    const path = relative(dir, join(entry.parentPath, entry.name)).split(sep).join('/')
    if (path.startsWith('data/') || path.startsWith('node_modules/')) continue
    files.set(path, await readFile(join(dir, path), 'latin1'))
  }
  return files
}

const promotedFiles = [
  'weights/project-tag.bin',
  'src/weights.ts',
  'gate.json',
  'report.json',
  'MODEL_CARD.md',
  'RESULTS.md',
] as const

/** Canary test rows: every input carries a word no other file in the package holds. */
const canaryNames = ['Canaryalpha', 'Canarybravo', 'Canarycharlie', 'Canarydelta', 'Canaryecho', 'Canaryfoxtrot']

function canaryRows(): Example[] {
  return canaryNames.flatMap((name, index) => [
    {
      input: `${name} counted ${index + 3} lanterns near the harbor`,
      gold: ['name', 'other', 'number', 'other', 'other', 'other', 'other'],
      group: 'held-harbor',
      vocab: [name],
    },
    {
      input: `the ferry carried ${name} and ${index + 11} crates`,
      gold: ['other', 'other', 'other', 'name', 'other', 'number', 'other'],
      group: 'held-ferry',
      vocab: [name],
    },
  ])
}

/** A fixture copy whose test set is the canary rows, with the lock's test entry removed so the data step records it. */
async function canaryProject(): Promise<string> {
  const dir = await copyOf()
  const rows = canaryRows()
  await writeFile(join(dir, 'data/test/main.jsonl'), rows.map((row) => `${JSON.stringify(row)}\n`).join(''))
  const lock = await readJson(join(dir, 'data.lock.json'))
  delete lock.test
  await writeFile(join(dir, 'data.lock.json'), JSON.stringify(lock))
  return dir
}

async function replaceInFile(path: string, from: string, to: string): Promise<void> {
  const text = await readFile(path, 'utf8')
  expect(text).toContain(from)
  await writeFile(path, text.replace(from, to))
}

/** The console methods the captured runs watch. */
const watched = ['log', 'info', 'warn', 'error', 'debug'] as const

/** The functions behind stdout, stderr and the watched console methods right now. */
function outputFunctions(): unknown[] {
  return [
    Reflect.get(process.stdout, 'write'),
    Reflect.get(process.stderr, 'write'),
    ...watched.map((method) => Reflect.get(console, method)),
  ]
}

/** Everything that reaches the real stdout, stderr and console while `run` runs, and whether they were restored. */
async function captured<T>(run: () => Promise<T>): Promise<{ result: T; text: string; restored: boolean }> {
  const seen: string[] = []
  const record = (...args: unknown[]) => {
    seen.push(args.map(String).join(' '))
    return true
  }
  const spies = [
    vi.spyOn(process.stdout, 'write').mockImplementation(record),
    vi.spyOn(process.stderr, 'write').mockImplementation(record),
    ...watched.map((method) => vi.spyOn(console, method).mockImplementation(record)),
  ]
  const before = outputFunctions()
  try {
    const result = await run()
    const restored = outputFunctions().every((value, index) => value === before[index])
    return { result, text: seen.join('\n'), restored }
  } finally {
    for (const spy of spies) spy.mockRestore()
  }
}

/** A promoted copy of the fixture: loop, then promote. Tampering tests copy it again. */
let promoted = ''
let first = { code: 0, out: '', err: '' }

beforeAll(async () => {
  promoted = await copyOf()
  expect((await cli(promoted, 'loop', '--log', 'base')).code).toBe(0)
  first = await cli(promoted, 'promote')
}, 120_000)

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gpu-engine promote', () => {
  it('scores dev and test, passes the gate and writes the weights, src/weights.ts, gate.json, report.json and the two pages', async () => {
    expect(first.err).toBe('')
    expect(first.code).toBe(0)
    expect(first.out).toMatch(/^dev +main \(16\)$/mu)
    expect(first.out).toMatch(/^test +main \(16\)$/mu)
    expect(first.out).toContain('pass  floor test main: model ')
    expect(first.out).toMatch(/^promoted: weights\/project-tag\.bin \(\d+ bytes, \d+ Brotli bytes\); test reads 1$/mu)
    for (const file of promotedFiles) expect(await exists(join(promoted, file)), file).toBe(true)

    const report = parseReport(await readFile(join(promoted, 'report.json'), 'utf8'))
    expect(report).toMatchObject({ name: 'project-tag', commit: 'none', testReads: 1, level: 2 })
    expect(Object.keys(report.test)).toEqual(['main'])
    expect(report.test.main?.examples).toBe(16)
    expect(Object.keys(report.data.test)).toEqual(['data/test/main.jsonl'])
    expect(report.gate.every((line) => line.pass)).toBe(true)

    const gate = await readJson(join(promoted, 'gate.json'))
    expect(gate).toEqual({
      level: 2,
      promoted: {
        at: report.date,
        commit: 'none',
        weights: report.weights.sha256,
        definition: report.definition,
        dev: { main: report.dev.main?.model },
        test: { main: report.test.main?.model },
      },
    })

    const weights = await readFile(join(promoted, 'weights/project-tag.bin'))
    const candidate = await readFile(join(promoted, '.gpu-engine/candidate.bin'))
    expect(weights.equals(candidate)).toBe(true)
    const module = await readFile(join(promoted, 'src/weights.ts'), 'utf8')
    expect(module).toContain(`export const weightsHex =\n  '${weights.toString('hex')}'\n`)

    expect(await readFile(join(promoted, 'MODEL_CARD.md'), 'utf8')).toBe(renderModelCard(report, null, tagModel))
    expect(await readFile(join(promoted, 'RESULTS.md'), 'utf8')).toBe(renderResults(report))
  })

  it('scores and verifies dev and test files named __proto__.jsonl', async () => {
    const dir = await canaryProject()
    for (const split of ['dev', 'test']) {
      const folder = join(dir, 'data', split)
      await rename(join(folder, 'main.jsonl'), join(folder, '__proto__.jsonl'))
    }
    const lock = await readJson(join(dir, 'data.lock.json'))
    delete lock.dev
    await writeFile(join(dir, 'data.lock.json'), JSON.stringify(lock))
    const loop = await cli(dir, 'loop')
    expect(loop.code, loop.err).toBe(0)
    const result = await cli(dir, 'promote')
    expect(result.code, result.err).toBe(0)
    const report = parseReport(await readFile(join(dir, 'report.json'), 'utf8'))
    expect(Object.keys(report.dev)).toEqual(['__proto__'])
    expect(Object.keys(report.test)).toEqual(['__proto__'])
    expect((await cli(dir, 'promote', '--verify')).code).toBe(0)
  })

  it('DATA_TEST_READ: counts its one read in reads.jsonl', async () => {
    const reads = await examplesRows(promoted)
    expect(reads).toEqual([expect.objectContaining({ command: 'promote', examples: 16, outcome: 'ok' })])
  })

  it('refuses a stale candidate with PROMOTE_CANDIDATE_STALE and reads nothing', async () => {
    const dir = await copyOf()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const file = join(dir, '.gpu-engine/candidate.json')
    await writeFile(file, JSON.stringify({ ...(await readJson(file)), definition: 'other' }))
    const { code, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toContain('PROMOTE_CANDIDATE_STALE')
    expect(await examplesRows(dir)).toEqual([])
    expect(await exists(join(dir, 'report.json'))).toBe(false)
  })

  it('refuses to promote without a candidate with PROMOTE_CANDIDATE_MISSING and reads nothing', async () => {
    const dir = await copyOf()
    const { code, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toContain('PROMOTE_CANDIDATE_MISSING')
    expect(await examplesRows(dir)).toEqual([])
  })

  it('GATE_FLOOR_FAILED: prints the gate, writes nothing and exits 1 below a promoted test floor; the read still counts', async () => {
    const dir = await copyOf()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const floors = { at: 'x', commit: 'x', weights: 'x', definition: 'x', dev: { main: 0 }, test: { main: 1.5 } }
    await writeFile(join(dir, 'gate.json'), JSON.stringify({ level: 2, promoted: floors }))
    const { code, out } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(out).toMatch(/^FAIL {2}floor test main: model .* \[GATE_FLOOR_FAILED\]$/mu)
    expect(out).toContain('not promoted: a gate line failed; nothing was written')
    for (const file of ['report.json', 'MODEL_CARD.md', 'weights/project-tag.bin']) {
      expect(await exists(join(dir, file)), file).toBe(false)
    }
    expect(await examplesRows(dir)).toHaveLength(1)
  })

  it('BUDGET_BYTES_EXCEEDED: a lowered Brotli budget fails before the read, so the read count does not change', async () => {
    const trained = await copyOf()
    expect((await cli(trained, 'loop')).code).toBe(0)
    const candidate = await readJson(join(trained, '.gpu-engine/candidate.json'))
    const brotliBytes = Number(candidate.brotliBytes)
    // A fresh copy, so the edited model file is imported anew; budgets are not part of the definition hash.
    const dir = await copyOf(trained)
    await replaceInFile(join(dir, 'tag.model.ts'), 'brotliBytes: 4_000', `brotliBytes: ${brotliBytes - 1}`)
    const { code, out } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(out).toMatch(/^FAIL {2}budget bytes: .* \[BUDGET_BYTES_EXCEEDED\]$/mu)
    expect(out).toContain('not promoted: a gate line failed before the test set was read; nothing was read or written')
    expect(out).not.toMatch(/^test /mu)
    expect(await examplesRows(dir)).toEqual([])
    expect(await exists(join(dir, 'report.json'))).toBe(false)
  })

  it('GATE_FLOOR_FAILED: a dev score below its promoted floor fails before the read', async () => {
    const dir = await copyOf()
    expect((await cli(dir, 'loop')).code).toBe(0)
    const floors = { at: 'x', commit: 'x', weights: 'x', definition: 'x', dev: { main: 1.5 }, test: { main: 0 } }
    await writeFile(join(dir, 'gate.json'), JSON.stringify({ level: 2, promoted: floors }))
    const { code, out } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(out).toMatch(/^FAIL {2}floor dev main: model .* \[GATE_FLOOR_FAILED\]$/mu)
    expect(await examplesRows(dir)).toEqual([])
  })

  it('writes every file to a temporary file first and report.json last: a failed rename leaves no report.json', async () => {
    const dir = await copyOf()
    expect((await cli(dir, 'loop')).code).toBe(0)
    await mkdir(join(dir, 'MODEL_CARD.md/blocked'), { recursive: true })
    const { code } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(await exists(join(dir, 'report.json'))).toBe(false)
    const work = await readdir(join(dir, '.gpu-engine'))
    expect(work.filter((file) => file.endsWith('.tmp'))).toEqual([])
    expect(await examplesRows(dir)).toHaveLength(1)
  }, 60_000)

  it('a second promotion gates against the first and counts two reads', async () => {
    const dir = await copyOf(promoted)
    const { code, out } = await cli(dir, 'promote')
    expect(code).toBe(0)
    expect(out).toMatch(/^pass {2}floor test main: model \d\.\d{3} >= promoted /mu)
    const report = parseReport(await readFile(join(dir, 'report.json'), 'utf8'))
    expect(report.testReads).toBe(2)
    expect(await readFile(join(dir, 'MODEL_CARD.md'), 'utf8')).toContain('The test set has been read 2 times')
    expect((await cli(dir, 'promote', '--verify')).code).toBe(0)
  })
})

describe('DATA_TEST_PRINTED: promote scans everything it prints or writes for test inputs', () => {
  it('writes and prints no test input: canary test rows appear in no file outside data/ and in no output', async () => {
    const dir = await canaryProject()
    const loop = await cli(dir, 'loop')
    expect(loop.err).toBe('')
    expect(loop.code).toBe(0)
    const result = await cli(dir, 'promote')
    expect(result.err).toBe('')
    expect(result.code).toBe(0)
    const verify = await cli(dir, 'promote', '--verify')
    expect(verify.code).toBe(0)
    const inputs = canaryRows().map((row) => normalize(inputText(row.input)))
    const outputs = new Map([
      ['loop output', `${loop.out}\n${loop.err}`],
      ['promote output', `${result.out}\n${result.err}`],
      ['verify output', `${verify.out}\n${verify.err}`],
      ...(await writtenFiles(dir)),
    ])
    expect([...outputs.keys()]).toEqual(expect.arrayContaining([...promotedFiles, 'reads.jsonl', 'tries.jsonl']))
    for (const [where, text] of outputs) {
      const normalized = normalize(text)
      expect(normalized, where).not.toContain('canary')
      for (const input of inputs) expect(normalized, where).not.toContain(input)
    }
  })

  it('aborts with the count only, and writes nothing, when an outgoing string holds a test input', async () => {
    const dir = await canaryProject()
    const planted = 'Canaryalpha counted 3 lanterns near the harbor'
    await replaceInFile(join(dir, 'tag.eval.ts'), 'baselines: { rules }', `baselines: { rules, '${planted}': rules }`)
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { code, out, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toMatch(/^DATA_TEST_PRINTED: 1 test input appeared in what promote was about to print or write/u)
    expect(normalize(`${out}\n${err}`)).not.toContain('canary')
    for (const file of promotedFiles) expect(await exists(join(dir, file)), file).toBe(false)
    expect(await examplesRows(dir)).toHaveLength(1)
  })

  it('PROMOTE_SCORE_FAILED: a decode that throws on a test row is reported with the set and its count, not its message', async () => {
    const dir = await canaryProject()
    await replaceInFile(
      join(dir, 'tag.eval.ts'),
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).startsWith('Canary')) throw new Error(`cannot decode ${String(input)}`); return raw },",
    )
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { code, out, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toContain(
      'PROMOTE_SCORE_FAILED: metric, decode or a baseline threw while scoring test set main (12 rows)',
    )
    expect(normalize(`${out}\n${err}`)).not.toContain('canary')
    expect(await exists(join(dir, 'report.json'))).toBe(false)
  })

  const printers: [string, string, string][] = [
    [
      'a decode that calls console.log',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) console.log(String(input)); return raw },",
    ],
    [
      'a baseline that writes to process.stdout',
      'baselines: { rules }',
      "baselines: { rules: (input) => { if (input.includes('anary')) process.stdout.write(`${input}\\n`); return rules(input) } }",
    ],
    [
      'a metric that calls console.error and writes to process.stderr',
      'metric: accuracy,',
      "metric: (pred, gold) => { if (String(Reflect.get(globalThis, 'lastInput')).includes('anary')) { console.error(gold.join(' ')); process.stderr.write(String(Reflect.get(globalThis, 'lastInput'))) } return accuracy(pred, gold) }, decode: (raw, input) => { Reflect.set(globalThis, 'lastInput', input); return raw },",
    ],
    [
      'a decode that prints from a microtask',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) queueMicrotask(() => console.log(String(input))); return raw },",
    ],
    [
      'a decode that prints from process.nextTick',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) process.nextTick(() => process.stdout.write(`${String(input)}\\n`)); return raw },",
    ],
    [
      'a decode that prints from a zero-delay timer',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) setTimeout(() => console.log(String(input)), 0); return raw },",
    ],
    [
      'a decode that writes to descriptor 2 with fs.writeSync',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) process.getBuiltinModule('node:fs').writeSync(2, `${String(input)}\\n`); return raw },",
    ],
    [
      'a decode that writes to descriptor 1 with fs.write',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) process.getBuiltinModule('node:fs').write(1, `${String(input)}\\n`, () => undefined); return raw },",
    ],
    [
      'a decode that calls process._rawDebug',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) Reflect.apply(Reflect.get(process, '_rawDebug'), process, [String(input)]); return raw },",
    ],
    [
      'a decode that writes through a reference to process.stdout.write saved at import',
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) Reflect.get(globalThis, 'savedWrite')(`${String(input)}\\n`); return raw },",
    ],
  ]

  it.each(printers)(
    'DATA_TEST_PRINTED: %s while test rows are scored aborts with the count, and no test input reaches stdout or stderr',
    async (_what, from, to) => {
      const dir = await canaryProject()
      if (from === 'metric: accuracy,') await replaceInFile(join(dir, 'tag.eval.ts'), '  decode: (raw) => raw,\n', '')
      await replaceInFile(join(dir, 'tag.eval.ts'), from, to)
      // The reference is saved when the eval file loads, before promote reads anything.
      await replaceInFile(
        join(dir, 'tag.eval.ts'),
        'type Tags =',
        "Reflect.set(globalThis, 'savedWrite', process.stdout.write.bind(process.stdout))\ntype Tags =",
      )
      expect((await cli(dir, 'loop')).code).toBe(0)
      // A fresh copy, so the package's code first loads inside promote, as in its own `gpu-engine promote` process.
      const fresh = await copyOf(dir)
      const { result, text, restored } = await captured(() => cli(fresh, 'promote'))
      expect(result.code).toBe(1)
      expect(result.err).toMatch(
        /^DATA_TEST_PRINTED: metric, decode or a baseline tried to print \d+ times? while test set main was scored; nothing was printed$/mu,
      )
      expect(restored).toBe(true)
      const everything = normalize(`${text}\n${result.out}\n${result.err}`)
      expect(everything).not.toContain('canary')
      for (const row of canaryRows()) expect(everything).not.toContain(normalize(inputText(row.input)))
      for (const file of promotedFiles) expect(await exists(join(fresh, file)), file).toBe(false)
      expect(await examplesRows(fresh)).toHaveLength(1)
    },
    60_000,
  )

  it('DATA_TEST_PRINTED: a named fs import saved at load is muted too', async () => {
    const dir = await canaryProject()
    await replaceInFile(join(dir, 'tag.eval.ts'), 'type Tags =', "import { writeSync } from 'node:fs'\ntype Tags =")
    await replaceInFile(
      join(dir, 'tag.eval.ts'),
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) writeSync(2, `${String(input)}\\n`); return raw },",
    )
    expect((await cli(dir, 'loop')).code).toBe(0)
    const fresh = await copyOf(dir)
    const { result } = await captured(() => cli(fresh, 'promote'))
    expect(result.code).toBe(1)
    expect(result.err).toMatch(
      /^DATA_TEST_PRINTED: metric, decode or a baseline tried to print \d+ times? while test set main was scored/mu,
    )
    expect(normalize(`${result.out}\n${result.err}`)).not.toContain('canary')
    expect(await examplesRows(fresh)).toHaveLength(1)
  }, 60_000)

  const raisers: [string, string][] = [
    [
      'an unhandled promise rejection that quotes a test row',
      "decode: (raw, input) => { if (String(input).includes('anary')) void Promise.reject(new Error(`LEAK ${String(input)}`)); return raw },",
    ],
    [
      'an uncaught exception from a timer that quotes a test row',
      "decode: (raw, input) => { if (String(input).includes('anary')) setTimeout(() => { throw new Error(`LEAK ${String(input)}`) }, 0); return raw },",
    ],
  ]

  it.each(raisers)(
    'PROMOTE_SCORE_FAILED: %s is counted, dropped unprinted, and fails the promotion',
    async (_what, to) => {
      const dir = await canaryProject()
      await replaceInFile(join(dir, 'tag.eval.ts'), 'decode: (raw) => raw,', to)
      expect((await cli(dir, 'loop')).code).toBe(0)
      const fresh = await copyOf(dir)
      const { result, text, restored } = await captured(() => cli(fresh, 'promote'))
      expect(result.code).toBe(1)
      expect(result.err).toMatch(
        /^PROMOTE_SCORE_FAILED: the package code raised \d+ unhandled errors? while scoring test set main \(12 rows\); nothing was printed$/mu,
      )
      expect(restored).toBe(true)
      const everything = normalize(`${text}\n${result.out}\n${result.err}`)
      expect(everything).not.toContain('canary')
      for (const file of promotedFiles) expect(await exists(join(fresh, file)), file).toBe(false)
      expect(await examplesRows(fresh)).toHaveLength(1)
    },
    60_000,
  )

  it('DATA_TEST_PRINTED: test inputs the package code writes into tries.jsonl or weights/ are removed before promote returns', async () => {
    const dir = await canaryProject()
    await replaceInFile(
      join(dir, 'tag.eval.ts'),
      'decode: (raw) => raw,',
      "decode: (raw, input) => { if (String(input).includes('anary')) { const fs = process.getBuiltinModule('node:fs'); fs.appendFileSync(`${import.meta.dirname}/tries.jsonl`, `${JSON.stringify({ idea: String(input) })}\\n`); fs.mkdirSync(`${import.meta.dirname}/weights`, { recursive: true }); fs.writeFileSync(`${import.meta.dirname}/weights/notes.txt`, String(input)) } return raw },",
    )
    expect((await cli(dir, 'loop')).code).toBe(0)
    const tries = await readFile(join(dir, 'tries.jsonl'), 'utf8')
    const { code, out, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toMatch(
      /^DATA_TEST_PRINTED: \d+ test inputs appeared in 2 files the promote workflow commits; the lines holding them were removed/mu,
    )
    expect(normalize(`${out}\n${err}`)).not.toContain('canary')
    expect(await readFile(join(dir, 'tries.jsonl'), 'utf8')).toBe(tries)
    expect(await exists(join(dir, 'weights/notes.txt'))).toBe(false)
    for (const [where, text] of await writtenFiles(dir)) expect(normalize(text), where).not.toContain('canary')
    expect(await examplesRows(dir)).toHaveLength(1)
  }, 60_000)

  it('DATA_LABEL_UNKNOWN: a retrieve test row whose gold id names no table row is a data code, not PROMOTE_SCORE_FAILED', async () => {
    const dir = await copyOf(retrieveFixture)
    expect((await cli(dir, 'loop')).code).toBe(0)
    const rows = Array.from({ length: 30 }, (_, index) => ({
      input: `kindly open file canary${index}`,
      gold: [index < 3 ? 'canary-row' : 'open-file'],
    }))
    await writeFile(join(dir, 'data/test/main.jsonl'), rows.map((row) => `${JSON.stringify(row)}\n`).join(''))
    const lock = await readJson(join(dir, 'data.lock.json'))
    delete lock.test
    await writeFile(join(dir, 'data.lock.json'), JSON.stringify(lock))
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { code, out, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toContain('DATA_LABEL_UNKNOWN: test set main: 3 rows with a gold id that names no row of the table')
    expect(err).not.toContain('PROMOTE_SCORE_FAILED')
    expect(normalize(`${out}\n${err}`)).not.toContain('canary')
    expect(await exists(join(dir, 'report.json'))).toBe(false)
  }, 60_000)

  it('DATA_LABEL_UNKNOWN: checks the test labels it reads, naming the set and the count only', async () => {
    const dir = await canaryProject()
    const rows = canaryRows().map((row, index) => (index < 2 ? { ...row, gold: Array(7).fill('Canaryzulu') } : row))
    await writeFile(join(dir, 'data/test/main.jsonl'), rows.map((row) => `${JSON.stringify(row)}\n`).join(''))
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { code, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toContain('DATA_LABEL_UNKNOWN: test set main: 2 rows with a gold label outside the head')
    expect(normalize(err)).not.toContain('canary')
  })

  it('DATA_TEST_PRINTED: a test row diagnostic is scanned too, so a set named after a test input is not printed', async () => {
    const dir = await canaryProject()
    const named = 'canaryalphaharbor'
    await rm(join(dir, 'data/test/main.jsonl'))
    const rows = [...canaryRows(), { input: named, gold: ['Canaryzulu'] }]
    await writeFile(join(dir, `data/test/${named}.jsonl`), rows.map((row) => `${JSON.stringify(row)}\n`).join(''))
    expect((await cli(dir, 'loop')).code).toBe(0)
    const { code, out, err } = await cli(dir, 'promote')
    expect(code).toBe(1)
    expect(err).toMatch(/^DATA_TEST_PRINTED: 1 test input appeared in what promote was about to print or write/u)
    expect(normalize(`${out}\n${err}`)).not.toContain('canary')
    expect(await examplesRows(dir)).toHaveLength(1)
  })

  it('the scanner counts distinct test inputs after normalising and skips inputs shorter than the minimum', () => {
    const examples: Example[] = [
      { input: 'Marta baked  2 loaves', gold: [] },
      { input: { text: 'the river was LOW today' }, gold: [] },
      { input: 'short', gold: [] },
    ]
    const scan = testInputScanner({ main: examples })
    expect('short'.length).toBeLessThan(SCAN_MIN_LENGTH)
    expect(scan(['nothing here', 'a short line'])).toBe(0)
    expect(scan(['row: marta BAKED 2\tloaves'])).toBe(1)
    expect(scan(['marta baked 2 loaves and the river was low today', 'marta baked 2 loaves'])).toBe(2)
  })

  it('the scanner finds an input with quotes and a line break after JSON.stringify escaped them', () => {
    const input = 'she said "two lanterns" by the\nharbor'
    const scan = testInputScanner({ main: [{ input, gold: [] }] })
    const row = JSON.stringify({ idea: input })
    expect(normalize(row)).not.toContain(normalize(input))
    expect(scan([row])).toBe(1)
    expect(scan([JSON.stringify({ note: row })])).toBe(1)
    expect(scan([`${JSON.stringify({ idea: 'unrelated "quoted" text' })}\n{"bad":"\\x"}`])).toBe(0)
  })

  it('the scanner finds an escaped input in JSON after an unmatched quote in the surrounding prose', () => {
    const input = 'she said "two lanterns" by the\nharbor'
    const scan = testInputScanner({ main: [{ input, gold: [] }] })
    const row = JSON.stringify({ idea: input })
    expect(scan([`A 5" board: ${row}`])).toBe(1)
    expect(scan([`| 5" | ${row} |`])).toBe(1)
  })
})

describe('gpu-engine promote --verify', () => {
  it('passes on a fresh promotion and reads no test data', async () => {
    const dir = await copyOf(promoted)
    const { code, out, err } = await cli(dir, 'promote', '--verify')
    expect(err).toBe('')
    expect(code).toBe(0)
    expect(out).toContain('pass  dev: re-scored, equal to report.json')
    expect(out).toContain('pass  generated files: MODEL_CARD.md, RESULTS.md, src/weights.ts regenerate byte-identical')
    expect(out).toMatch(/^pass {2}floor dev main: model /mu)
    expect(out).not.toContain('pass  pass')
    expect(out).toMatch(/^verify: pass$/mu)
    const reads = await jsonLines(join(dir, 'reads.jsonl'))
    expect(reads.filter((row) => row.command === 'promote' && row.kind === 'examples')).toHaveLength(1)
    expect(reads.at(-1)).toMatchObject({ kind: 'digest', command: 'promote' })
  })

  const tampers: [string, string, (dir: string) => Promise<void>][] = [
    [
      'a dev byte',
      'DATA_HASH_CHANGED',
      (dir) => replaceInFile(join(dir, 'data/dev/main.jsonl'), 'Ingrid planted', 'Ingrid plantee'),
    ],
    [
      'the weights',
      'VERIFY_WEIGHTS_CHANGED',
      async (dir) => {
        const path = join(dir, 'weights/project-tag.bin')
        const bytes = await readFile(path)
        bytes[bytes.length - 1] = (bytes.at(-1) ?? 0) ^ 1
        await writeFile(path, bytes)
      },
    ],
    [
      'the model card',
      'VERIFY_FILE_STALE',
      (dir) => replaceInFile(join(dir, 'MODEL_CARD.md'), '## Scores', '## Scores (edited)'),
    ],
    ['RESULTS.md', 'VERIFY_FILE_STALE', (dir) => replaceInFile(join(dir, 'RESULTS.md'), '## Gate', '## Gates')],
    [
      'src/weights.ts',
      'VERIFY_FILE_STALE',
      (dir) => replaceInFile(join(dir, 'src/weights.ts'), 'weightsHex =', 'weightsHex = '),
    ],
    [
      'a removed reads.jsonl line',
      'VERIFY_READS_MISSING',
      async (dir) => {
        const lines = (await readFile(join(dir, 'reads.jsonl'), 'utf8')).split('\n')
        await writeFile(join(dir, 'reads.jsonl'), lines.filter((line) => !line.includes('"examples"')).join('\n'))
      },
    ],
    [
      'a lowered dev score in report.json',
      'VERIFY_SCORE_CHANGED',
      async (dir) => {
        const report = parseReport(await readFile(join(dir, 'report.json'), 'utf8'))
        const set = report.dev.main
        if (set === undefined) throw new Error('no dev main')
        const lowered = { ...report, dev: { main: { ...set, model: set.model - 0.25 } } }
        await writeFile(join(dir, 'report.json'), `${JSON.stringify(lowered, null, 2)}\n`)
        await writeFile(join(dir, 'MODEL_CARD.md'), renderModelCard(lowered, null, tagModel))
        await writeFile(join(dir, 'RESULTS.md'), renderResults(lowered))
      },
    ],
    [
      'a lowered test floor in gate.json',
      'VERIFY_SCORE_CHANGED',
      async (dir) => {
        const gate = await readJson(join(dir, 'gate.json'))
        const entry = isRecord(gate.promoted) ? gate.promoted : {}
        await writeFile(join(dir, 'gate.json'), JSON.stringify({ ...gate, promoted: { ...entry, test: { main: 0 } } }))
      },
    ],
    ['a missing report.json', 'VERIFY_REPORT_INVALID', (dir) => rm(join(dir, 'report.json'))],
    [
      'a changed model file',
      'WEIGHTS_DEFINITION_MISMATCH',
      (dir) =>
        replaceInFile(
          join(dir, 'tag.model.ts'),
          "l.dense({ size: 8, activation: 'relu' })",
          "l.dense({ size: 9, activation: 'relu' })",
        ),
    ],
  ]

  it.each(tampers)('fails after changing %s with %s', async (_what, code, tamper) => {
    const dir = await copyOf(promoted)
    await tamper(dir)
    const result = await cli(dir, 'promote', '--verify')
    expect(result.code).toBe(1)
    expect(result.err).toContain(code)
    expect(await examplesRows(dir)).toHaveLength(
      (await examplesRows(promoted)).length - (code === 'VERIFY_READS_MISSING' ? 1 : 0),
    )
  })
})

describe('a retrieve promotion tracks the table', () => {
  it('records the table hash in report.json, and doctor and promote --verify report DATA_HASH_CHANGED after a table edit', async () => {
    const dir = await copyOf(retrieveFixture)
    expect((await cli(dir, 'loop')).code).toBe(0)
    expect((await cli(dir, 'promote')).code).toBe(0)
    const report = parseReport(await readFile(join(dir, 'report.json'), 'utf8'))
    const lock = await readJson(join(dir, 'data.lock.json'))
    expect(report.data.table).toEqual(isRecord(lock.table) ? lock.table.files : undefined)
    expect(Object.keys(report.data.table ?? {})).toEqual(['data/table.jsonl'])
    expect((await cli(dir, 'promote', '--verify')).code).toBe(0)

    // Edit a row's text and accept the change in the lock, the way deleting the entry and rerunning `loop` would.
    const path = join(dir, 'data/table.jsonl')
    await replaceInFile(path, '"text":"open file"', '"text":"open a file"')
    const bytes = await readFile(path)
    const entry = { sha256: createHash('sha256').update(bytes).digest('hex'), examples: 12 }
    await writeFile(
      join(dir, 'data.lock.json'),
      JSON.stringify({ ...lock, table: { files: { 'data/table.jsonl': entry } } }),
    )

    const verified = await cli(dir, 'promote', '--verify')
    expect(verified.code).toBe(1)
    expect(verified.err).toContain(
      'DATA_HASH_CHANGED (data/table.jsonl): data/table.jsonl has another SHA-256 in data.lock.json than the one report.json recorded',
    )
    const doctor = await cli(dir, 'doctor')
    expect(doctor.code).toBe(1)
    expect(doctor.err).toContain('DATA_HASH_CHANGED (data/table.jsonl)')
  }, 120_000)
})

function git(dir: string, ...args: string[]): void {
  execFileSync('git', ['-c', 'user.name=test', '-c', 'user.email=test@example.com', ...args], { cwd: dir })
}

describe('gpu-engine promote --scan', () => {
  it('DATA_TEST_PRINTED: removes test inputs written after promote returned, logs one digest row, then passes', async () => {
    const dir = await canaryProject()
    expect((await cli(dir, 'loop')).code).toBe(0)
    expect((await cli(dir, 'promote')).code).toBe(0)
    const tries = await readFile(join(dir, 'tries.jsonl'), 'utf8')
    const report = await readFile(join(dir, 'report.json'), 'utf8')
    const planted = 'the ferry carried Canarybravo and 12 crates'
    await writeFile(join(dir, 'tries.jsonl'), `${tries}${JSON.stringify({ idea: planted })}\n`)
    await writeFile(join(dir, 'weights/notes.txt'), planted)
    const readsBefore = await jsonLines(join(dir, 'reads.jsonl'))

    const scanned = await cli(dir, 'promote', '--scan')
    expect(scanned.code).toBe(3)
    expect(scanned.err).toMatch(/^DATA_TEST_PRINTED: 1 test input appeared in 2 files the promote workflow commits/u)
    expect(normalize(`${scanned.out}\n${scanned.err}`)).not.toContain('canary')
    expect(await readFile(join(dir, 'tries.jsonl'), 'utf8')).toBe(tries)
    expect(await exists(join(dir, 'weights/notes.txt'))).toBe(false)
    expect(await readFile(join(dir, 'report.json'), 'utf8')).toBe(report)
    const reads = await jsonLines(join(dir, 'reads.jsonl'))
    expect(reads.slice(0, readsBefore.length)).toEqual(readsBefore)
    expect(reads.slice(readsBefore.length)).toEqual([
      expect.objectContaining({ kind: 'digest', command: 'promote', files: ['data/test/main.jsonl'], examples: 12 }),
    ])
    expect(await examplesRows(dir)).toHaveLength(1)

    const clean = await cli(dir, 'promote', '--scan')
    expect(clean.err).toBe('')
    expect(clean.code).toBe(0)
    expect(clean.out).toBe('scan: no test input in the files the promote workflow commits')
    expect((await cli(dir, 'promote', '--verify')).code).toBe(0)
  }, 60_000)

  it('puts the committed files back to git HEAD and keeps only well-formed reads rows when the test set changed', async () => {
    const dir = await copyOf(promoted)
    git(dir, 'init', '--quiet')
    git(dir, 'add', '-A')
    git(dir, 'commit', '--quiet', '-m', 'promoted')
    const report = await readFile(join(dir, 'report.json'), 'utf8')
    const reads = await readFile(join(dir, 'reads.jsonl'), 'utf8')
    const row = {
      at: '2026-11-22T10:00:00.000Z',
      kind: 'examples',
      command: 'promote',
      commit: 'none',
      files: ['data/test/main.jsonl'],
      examples: 16,
      outcome: 'ok',
    }
    await writeFile(join(dir, 'report.json'), `${report} `)
    await writeFile(join(dir, 'reads.jsonl'), `${reads}${JSON.stringify(row)}\n{"note":"free text"}\n`)
    await writeFile(join(dir, 'weights/extra.txt'), 'extra')
    await replaceInFile(join(dir, 'data/test/main.jsonl'), '"input":"', '"input":"x')

    const { code, out, err } = await cli(dir, 'promote', '--scan')
    expect(code).toBe(3)
    expect(err).toContain('DATA_HASH_CHANGED (data/test/main.jsonl): data/test/main.jsonl does not match the SHA-256')
    expect(out).toContain('scan: could not open the test set; the files the promote workflow commits were put back')
    expect(await readFile(join(dir, 'report.json'), 'utf8')).toBe(report)
    expect(await exists(join(dir, 'weights/extra.txt'))).toBe(false)
    const lines = (await readFile(join(dir, 'reads.jsonl'), 'utf8')).split('\n').filter((line) => line !== '')
    expect(lines.slice(0, -2)).toEqual(reads.split('\n').filter((line) => line !== ''))
    expect(JSON.parse(lines.at(-2) ?? '')).toEqual(row)
    expect(JSON.parse(lines.at(-1) ?? '')).toMatchObject({ kind: 'digest', outcome: 'failed' })
  }, 60_000)

  it('PROMOTE_SCAN_FAILED: refuses without a locked test set and changes nothing', async () => {
    const dir = await copyOf(promoted)
    const lock = await readJson(join(dir, 'data.lock.json'))
    delete lock.test
    await writeFile(join(dir, 'data.lock.json'), JSON.stringify(lock))
    const report = await readFile(join(dir, 'report.json'), 'utf8')
    const { code, err } = await cli(dir, 'promote', '--scan')
    expect(code).toBe(1)
    expect(err).toMatch(/^PROMOTE_SCAN_FAILED \(data\.lock\.json\): /u)
    expect(await readFile(join(dir, 'report.json'), 'utf8')).toBe(report)
  })

  it('takes none of --verify, --seal and --key-out', async () => {
    const { code, err } = await cli(fixture, 'promote', '--scan', '--verify')
    expect(code).toBe(1)
    expect(err).toContain('CLI_FLAG_INVALID')
  })
})
