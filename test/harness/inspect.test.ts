import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { plan } from '../../src/kit/plan.ts'
import { encode, toWeightsFile } from '../../src/kit/weights.ts'
import { loadProject } from '../../src/harness/project.ts'
import { cli } from './cli.ts'

/** Every open of a file inside a `data/test` folder. */
const { testOpens, record } = vi.hoisted(() => {
  const opens: string[] = []
  return {
    testOpens: opens,
    record: (path: unknown) => {
      if (String(path).split(/[\\/]/u).join('/').includes('/data/test/')) opens.push(String(path))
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

async function copyOf(source: string, child = ''): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-inspect-'))
  temps.push(dir)
  await cp(source, dir, { recursive: true })
  return join(dir, child)
}

async function readsLog(dir: string): Promise<string> {
  try {
    return await readFile(join(dir, 'reads.jsonl'), 'utf8')
  } catch {
    return ''
  }
}

/** The six parts SPEC.md section 6 (Inspect) lists, in order. */
const parts = [
  /^tokens: \d+ \(input\.max 16\)$/mu,
  /^feature rows: 4 slots per token \(shape 2, hash\(64, k 2\) 2\)/mu,
  /^raw output: \d+ logits, one per label \(number, name, other\)/mu,
  /^decoded result: \[/mu,
  /^backend: cpu$/mu,
  /^reason: auto chose cpu by the rule "no WebGPU entry point"/mu,
]

function expectSixParts(out: string): void {
  let from = 0
  for (const part of parts) {
    const match = part.exec(out.slice(from))
    expect(match, String(part)).not.toBeNull()
    from += (match?.index ?? 0) + 1
  }
}

const text = 'Marta baked 2 loaves'

let candidate = ''
let promoted = ''
let poison = ''

beforeAll(async () => {
  candidate = await copyOf(fixture)
  expect((await cli(candidate, 'loop')).code).toBe(0)
  promoted = await copyOf(candidate)
  expect((await cli(promoted, 'promote')).code).toBe(0)
  poison = await copyOf(fixture, 'poison')
  expect((await cli(poison, 'loop')).code).toBe(0)
}, 120_000)

beforeEach(() => {
  testOpens.length = 0
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gpu-engine inspect', () => {
  it('prints the tokens, feature rows, raw output, decoded result, backend and reason of the promoted weights', async () => {
    const { code, out, err } = await cli(promoted, 'inspect', text)
    expect(err).toBe('')
    expect(code).toBe(0)
    expectSixParts(out)
    expect(out).toContain('weights: weights/project-tag.bin (promoted, ')
    const { definition } = JSON.parse(await readFile(join(promoted, 'report.json'), 'utf8'))
    expect(out).toMatch(new RegExp(`^definition: ${definition}$`, 'mu'))
    expect(out).not.toContain('nothing is promoted')
    expect(out).toMatch(/^ {2}0 {2}"Marta" {3}0-5$/mu)
    expect(out).toMatch(/^ {2}0 {2}"Marta" {3}shape \[2, 11\] {2}hash\(64, k 2\) \[\d+, \d+\]$/mu)
    expect(out).toMatch(/^ {2}2 {2}"2" {7}number -?\d+\.\d{4} {2}name -?\d+\.\d{4} {2}other -?\d+\.\d{4}$/mu)
    expect(out).toMatch(/^head output: \["(number|name|other)"(,"(number|name|other)"){3}\]$/mu)
  })

  it('runs the candidate with a note when nothing is promoted', async () => {
    const { code, out } = await cli(candidate, 'inspect', text)
    expect(code).toBe(0)
    expectSixParts(out)
    expect(out).toContain('weights: .gpu-engine/candidate.bin (')
    expect(out).toContain('note: nothing is promoted (weights/project-tag.bin does not exist)')
  })

  it('DATA_TEST_READ: on the poison fixture it prints all six parts, opens no test file and logs no read', async () => {
    const before = await readsLog(poison)
    const { code, out, err } = await cli(poison, 'inspect', text)
    expect(err).toBe('')
    expect(code).toBe(0)
    expectSixParts(out)
    expect(out).not.toMatch(/POISON/u)
    expect(testOpens).toEqual([])
    expect(await readsLog(poison)).toBe(before)
  })

  it('says how many tokens fall after input.max and shows output for the first max only', async () => {
    const long = Array.from({ length: 20 }, () => 'word').join(' ')
    const { code, out } = await cli(promoted, 'inspect', long)
    expect(code).toBe(0)
    expect(out).toContain('tokens: 20 (input.max 16)')
    expect(out).toContain('  4 more after input.max: no feature rows and no output')
    expect(out).toContain('raw output: 48 logits, one per label (number, name, other) for each of 16 tokens')
  })

  it('runs empty text and prints an empty result', async () => {
    const { code, out } = await cli(promoted, 'inspect', '')
    expect(code).toBe(0)
    expect(out).toContain('tokens: 0 (input.max 16)')
    expect(out).toContain('decoded result: []')
  })

  it('exits 1 with PROMOTE_CANDIDATE_MISSING without weights, after the tokens and feature rows', async () => {
    const dir = await copyOf(fixture)
    const { code, out, err } = await cli(dir, 'inspect', text)
    expect(code).toBe(1)
    expect(out).toMatch(/^tokens: 4 /mu)
    expect(out).toMatch(/^feature rows: /mu)
    expect(err).toMatch(/^PROMOTE_CANDIDATE_MISSING: /u)
  })

  it('runs the candidate trained from a model changed after promotion, with no mismatch', async () => {
    const dir = await copyOf(promoted)
    const path = join(dir, 'tag.model.ts')
    await writeFile(
      path,
      (await readFile(path, 'utf8')).replace(
        "l.dense({ size: 8, activation: 'relu' })",
        "l.dense({ size: 6, activation: 'relu' })",
      ),
    )
    // The gate may fail against the promoted floor; the candidate is written either way.
    expect((await cli(dir, 'loop')).out).toContain('candidate: .gpu-engine/candidate.bin')
    const { code, out, err } = await cli(dir, 'inspect', text)
    expect(err).toBe('')
    expect(code).toBe(0)
    expectSixParts(out)
    expect(out).toContain('weights: .gpu-engine/candidate.bin (')
    expect(out).toContain(
      'note: weights/project-tag.bin was promoted from another model definition; running the candidate of the last `gpu-engine loop`, trained from the model file',
    )
    expect(out).toMatch(/^definition: [0-9a-f]{16}$/mu)
  })

  it('exits 1 with WEIGHTS_DEFINITION_MISMATCH, saying a changed model is expected while tuning, before a loop', async () => {
    const dir = await copyOf(promoted)
    const path = join(dir, 'tag.model.ts')
    await writeFile(
      path,
      (await readFile(path, 'utf8')).replace(
        "l.dense({ size: 8, activation: 'relu' })",
        "l.dense({ size: 6, activation: 'relu' })",
      ),
    )
    const { code, out, err } = await cli(dir, 'inspect', text)
    expect(code).toBe(1)
    expect(out).toMatch(/^reason: the model did not load: WEIGHTS_DEFINITION_MISMATCH/mu)
    const { definition } = JSON.parse(await readFile(join(dir, 'report.json'), 'utf8'))
    expect(out).toMatch(new RegExp(`^definition: ${definition}; the model file hashes to [0-9a-f]{16}$`, 'mu'))
    expect(err).toMatch(/^WEIGHTS_DEFINITION_MISMATCH: /u)
    expect(err).toContain('expected while tuning')
    expect(err).toContain('promote once')
  })

  it('names the promoted file when the candidate is the promoted weights, and runs a newer matching candidate', async () => {
    const dir = await copyOf(promoted)
    const same = await cli(dir, 'inspect', text)
    expect(same.out).toContain('weights: weights/project-tag.bin (promoted, ')
    const latest = join(dir, '.gpu-engine/candidate.bin')
    await writeFile(latest, await readFile(join(dir, '.gpu-engine/checkpoints/seed-1-last.bin')))
    const bytes = await readFile(latest)
    expect(bytes.equals(await readFile(join(dir, 'weights/project-tag.bin')))).toBe(false)
    const { code, out } = await cli(dir, 'inspect', text)
    expect(code).toBe(0)
    expect(out).toContain(`weights: .gpu-engine/candidate.bin (${bytes.byteLength} bytes)`)
    expect(out).toContain(
      'note: running the candidate of the last `gpu-engine loop`, not the promoted weights/project-tag.bin',
    )
  })

  it('handles 135,000 tokens without overflowing the call stack in token, feature or raw output formatting', async () => {
    const dir = await copyOf(fixture)
    const modelPath = join(dir, 'tag.model.ts')
    await writeFile(modelPath, (await readFile(modelPath, 'utf8')).replace('max: 16,', 'max: 135_000,'))
    const project = await loadProject(dir)
    const modelPlan = plan(project.model)
    const weights = new Float32Array(modelPlan.size)
    await mkdir(join(dir, 'weights'), { recursive: true })
    await writeFile(join(dir, 'weights/project-tag.bin'), encode(toWeightsFile(modelPlan, weights)))

    const bigText = Array.from({ length: 135_000 }, () => 'w').join(' ')
    let lines = 0
    let sawTokensHeader = false
    let sawRawHeader = false
    let sawHeadOutput = false
    const err: string[] = []
    const code = await main(['inspect', bigText], {
      cwd: dir,
      print: (line) => {
        lines++
        if (line === 'tokens: 135000 (input.max 135000)') sawTokensHeader = true
        else if (line === 'raw output: 405000 logits, one per label (number, name, other) for each of 135000 tokens') {
          sawRawHeader = true
        } else if (line.startsWith('head output: [')) sawHeadOutput = true
      },
      printError: (line) => err.push(line),
    })
    expect(err).toEqual([])
    expect(code).toBe(0)
    expect(sawTokensHeader).toBe(true)
    expect(sawRawHeader).toBe(true)
    expect(sawHeadOutput).toBe(true)
    expect(lines).toBeGreaterThan(405_000)
  })
})

describe('gpu-engine inspect on a retrieve package', () => {
  const retrieve = join(import.meta.dirname, '../fixtures/project-retrieve')
  let trained = ''

  beforeAll(async () => {
    trained = await copyOf(retrieve)
    expect((await cli(trained, 'loop')).code).toBe(0)
  }, 120_000)

  it('DATA_SET_MISSING: exits 1 with a coded error when the table file is gone', async () => {
    const dir = await copyOf(trained)
    const path = join(dir, 'retrieve.eval.ts')
    const source = await readFile(path, 'utf8')
    expect(source).toContain("table: 'data/table.jsonl',")
    await writeFile(path, source.replace("table: 'data/table.jsonl',", "table: 'data/gone.jsonl',"))
    const { code, err } = await cli(dir, 'inspect', 'open the settings')
    expect(code).toBe(1)
    expect(err).toMatch(/^DATA_SET_MISSING \(data\/gone\.jsonl\): /u)
  })

  it('DATA_ROW_INVALID: refuses a table with an empty or repeated id, as the data step does', async () => {
    for (const row of ['{"id":"","text":"nothing"}', 'REPEAT']) {
      const dir = await copyOf(trained)
      const path = join(dir, 'data/table.jsonl')
      const body = await readFile(path, 'utf8')
      const [first = ''] = body.split('\n')
      await writeFile(path, `${body}${row === 'REPEAT' ? first : row}\n`)
      const { code, err } = await cli(dir, 'inspect', 'open the settings')
      expect(code, row).toBe(1)
      expect(err, row).toMatch(/^DATA_ROW_INVALID \(data\/table\.jsonl:\d+\): /u)
    }
  })
})
