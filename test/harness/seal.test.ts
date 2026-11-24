// Level 3 end to end through the CLI: `promote --seal` encrypts the test set, every other command keeps working
// without the key, and `promote` runs only with CI=true and the key (SPEC.md section 7, Level 3).
// Vitest sets CI=true in CI, so every test here sets CI and GPU_ENGINE_TEST_KEY itself.
import { execFileSync, spawnSync } from 'node:child_process'
import { chmod, cp, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { parseLock } from '../../src/harness/dataset.ts'
import { parseReport } from '../../src/harness/report.ts'
import { loadProject } from '../../src/harness/project.ts'
import {
  checkSeal,
  KEY_VARIABLE,
  parseKey,
  PROMOTE_WORKFLOW,
  promoteWorkflow,
  sealKey,
} from '../../src/harness/seal.ts'
import { inputText, normalize, openSealedBytes, sealBytes } from '../../src/harness/sealed.ts'
import { parseRow } from '../../src/harness/io.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

async function tempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  temps.push(dir)
  return dir
}

async function copyOf(source: string): Promise<string> {
  const dir = await tempDir('gpu-engine-seal-')
  await cp(source, dir, { recursive: true })
  return dir
}

async function cli(dir: string, ...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: dir, print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

/** Runs git in `dir` with a fixed author and no user or system config. */
function git(dir: string, ...args: string[]): string {
  return execFileSync('git', ['-c', 'user.name=test', '-c', 'user.email=test@example.com', ...args], {
    cwd: dir,
    encoding: 'utf8',
    env: { ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_NOSYSTEM: '1' },
  })
}

async function exists(path: string): Promise<boolean> {
  try {
    await stat(path)
    return true
  } catch {
    return false
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

async function readJson(path: string): Promise<Record<string, unknown>> {
  const value: unknown = JSON.parse(await readFile(path, 'utf8'))
  if (!isRecord(value)) throw new TypeError(`${path} is not an object`)
  return value
}

async function examplesRows(dir: string): Promise<Record<string, unknown>[]> {
  const text = await readFile(join(dir, 'reads.jsonl'), 'utf8')
  return text
    .split('\n')
    .filter((line) => line !== '')
    .map((line): unknown => JSON.parse(line))
    .filter(isRecord)
    .filter((row) => row.kind === 'examples')
}

/** The normalised inputs of the fixture's test set, to prove none of them is printed. */
let testInputs: string[] = []
/** A promoted copy of the fixture (level 2), then sealed. Tests copy it again. */
let sealed = ''
let keyFile = ''
let key = ''
let seal = { code: 0, out: '', err: '' }

function setEnv(ci: string, testKey: string): void {
  vi.stubEnv('CI', ci)
  vi.stubEnv(KEY_VARIABLE, testKey)
}

/** Declares a test generator in the eval file, as a scaffolded package does until it is removed. */
async function addTestGenerator(dir: string): Promise<void> {
  const file = join(dir, 'tag.eval.ts')
  const text = await readFile(file, 'utf8')
  expect(text).toContain('seed: 1,')
  await writeFile(file, text.replace('seed: 1,', 'seed: 1,\n    generate: { test: () => [] },'))
}

/** No output holds the key or a test input. */
function expectClean(text: string): void {
  expect(text).not.toContain(key)
  const normalized = normalize(text)
  for (const input of testInputs) expect(normalized).not.toContain(input)
}

beforeAll(async () => {
  vi.stubEnv('CI', 'false')
  vi.stubEnv(KEY_VARIABLE, '')
  const text = await readFile(join(fixture, 'data/test/main.jsonl'), 'utf8')
  testInputs = text
    .split('\n')
    .map((line) => parseRow(line))
    .filter((row) => row !== undefined)
    .map((row) => normalize(inputText(row.input)))
  expect(testInputs).toHaveLength(16)
  sealed = await copyOf(fixture)
  expect((await cli(sealed, 'loop', '--log', 'before the seal')).code).toBe(0)
  expect((await cli(sealed, 'promote')).code).toBe(0)
  keyFile = join(await tempDir('gpu-engine-key-'), 'nested/project-tag.key')
  seal = await cli(sealed, 'promote', '--seal', '--key-out', keyFile)
  key = (await readFile(keyFile, 'utf8')).trim()
  vi.unstubAllEnvs()
}, 120_000)

beforeEach(() => {
  setEnv('false', '')
})

afterEach(() => {
  vi.unstubAllEnvs()
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gpu-engine promote --seal', () => {
  it('encrypts the test file, deletes the plaintext and writes the key outside the tree with mode 0600, unprinted', async () => {
    expect(seal.err).toBe('')
    expect(seal.code).toBe(0)
    expect(seal.out).toContain(
      'sealed: data/test/main.jsonl -> data/test/main.jsonl.enc (16 rows); the plaintext is deleted',
    )
    expect(seal.out).toContain(`key: written to ${keyFile} (mode 0600); it is not printed`)
    expect(key).toMatch(/^[0-9a-f]{64}$/u)
    expectClean(`${seal.out}\n${seal.err}`)
    expect((await stat(keyFile)).mode & 0o777).toBe(0o600)
    expect(await exists(join(sealed, 'data/test/main.jsonl'))).toBe(false)
    const cipher = await readFile(join(sealed, 'data/test/main.jsonl.enc'))
    expect(cipher.subarray(0, 8).toString('latin1')).toBe('GPUESEAL')
    for (const input of testInputs) expect(normalize(cipher.toString('latin1'))).not.toContain(input)
    const plain = openSealedBytes(parseKey(key), 'data/test/main.jsonl', cipher)
    expect(new TextDecoder().decode(plain)).toBe(await readFile(join(fixture, 'data/test/main.jsonl'), 'utf8'))
  })

  it('records the ciphertext hash in the lock with the plaintext hash and keeps the fingerprints', async () => {
    const before = parseLock(await readFile(join(fixture, 'data.lock.json'), 'utf8'))
    const after = parseLock(await readFile(join(sealed, 'data.lock.json'), 'utf8'))
    const cipher = await readFile(join(sealed, 'data/test/main.jsonl.enc'))
    const { createHash } = await import('node:crypto')
    expect(after?.test?.files).toEqual({
      'data/test/main.jsonl.enc': {
        sha256: createHash('sha256').update(cipher).digest('hex'),
        examples: 16,
        plaintext: before?.test?.files['data/test/main.jsonl']?.sha256,
      },
    })
    expect(after?.test?.fingerprints).toEqual(before?.test?.fingerprints)
    expect(after?.train).toEqual(before?.train)
  })

  it('sets level 3 in gate.json, keeps the promoted entry and writes the promote workflow', async () => {
    const gate = await readJson(join(sealed, 'gate.json'))
    expect(gate.level).toBe(3)
    expect(isRecord(gate.promoted) && typeof gate.promoted.weights).toBe('string')
    const workflow = await readFile(join(sealed, PROMOTE_WORKFLOW), 'utf8')
    expect(workflow).toContain('workflow_dispatch:')
    expect(workflow).toContain(`${KEY_VARIABLE}: \${{ secrets.${KEY_VARIABLE} }}`)
    expect(workflow).toContain('gpu-engine loop --log "promote workflow"')
    expect(workflow).toContain('./node_modules/.bin/gpu-engine promote\n')
    expect(workflow).toContain('./node_modules/.bin/gpu-engine promote --scan || scan=$?')
    expect(workflow).toContain(
      'for path in weights src/weights.ts gate.json report.json MODEL_CARD.md RESULTS.md reads.jsonl tries.jsonl; do',
    )
    expect(workflow).toContain('exit "$scan"')
    expect(workflow.match(/set -euo pipefail/gu)?.length).toBe(4)
  })

  it('writes the key to ~/.gpu-engine/keys/<model name>.key by default', async () => {
    const dir = await copyOf(fixture)
    const home = await tempDir('gpu-engine-home-')
    vi.stubEnv('HOME', home)
    const { code, out } = await cli(dir, 'promote', '--seal')
    expect(code).toBe(0)
    const path = join(home, '.gpu-engine/keys/project-tag.key')
    expect(out).toContain(`key: written to ${path}`)
    expect((await stat(path)).mode & 0o777).toBe(0o600)
    expect(await exists(join(dir, 'data/test/main.jsonl'))).toBe(false)
  })

  const refusals: [string, (dir: string) => Promise<string[]>][] = [
    ['a key path inside the package', async () => ['--key-out', 'keys/test.key']],
    [
      'a key path that exists',
      async () => {
        const path = join(await tempDir('gpu-engine-key-'), 'taken.key')
        await writeFile(path, 'x')
        return ['--key-out', path]
      },
    ],
    [
      'an existing promote workflow',
      async (dir) => {
        await mkdir(join(dir, '.github/workflows'), { recursive: true })
        await writeFile(join(dir, PROMOTE_WORKFLOW), 'name: promote\n')
        return ['--key-out', join(await tempDir('gpu-engine-key-'), 'k')]
      },
    ],
  ]

  it.each(refusals)('SEAL_REFUSED: refuses %s and changes nothing', async (_what, prepare) => {
    const dir = await copyOf(fixture)
    const args = await prepare(dir)
    const { code, err } = await cli(dir, 'promote', '--seal', ...args)
    expect(code).toBe(1)
    expect(err).toContain('SEAL_REFUSED')
    expect(await exists(join(dir, 'data/test/main.jsonl'))).toBe(true)
    expect(await exists(join(dir, 'data/test/main.jsonl.enc'))).toBe(false)
    expect(await exists(join(dir, 'keys'))).toBe(false)
    expect(await readFile(join(dir, 'data.lock.json'), 'utf8')).toBe(
      await readFile(join(fixture, 'data.lock.json'), 'utf8'),
    )
  })

  it('SEAL_HISTORY_PLAINTEXT: warns, and still seals, when git history holds the plaintext test file', async () => {
    const dir = await copyOf(fixture)
    git(dir, 'init', '--quiet')
    git(dir, 'add', '-A')
    git(dir, 'commit', '--quiet', '-m', 'test set in plaintext')
    const { code, out, err } = await cli(
      dir,
      'promote',
      '--seal',
      '--key-out',
      join(await tempDir('gpu-engine-key-'), 'k'),
    )
    expect(code).toBe(0)
    expect(err).toMatch(
      /^SEAL_HISTORY_PLAINTEXT \(data\/test\/main\.jsonl\): git history holds 1 plaintext test file in 1 commit; the seal stands/u,
    )
    expect(out).toContain('sealed: data/test/main.jsonl -> data/test/main.jsonl.enc')
    expectClean(`${out}\n${err}`)
  })

  it('SEAL_HISTORY_PLAINTEXT: warns about a plaintext test file history holds under a name since deleted', async () => {
    const dir = await copyOf(fixture)
    await cp(join(dir, 'data/test/main.jsonl'), join(dir, 'data/test/early.jsonl'))
    git(dir, 'init', '--quiet')
    await writeFile(join(dir, '.git/info/exclude'), 'data/test/main.jsonl\n')
    git(dir, 'add', '-A')
    git(dir, 'commit', '--quiet', '-m', 'test set in plaintext under another name')
    git(dir, 'rm', '--quiet', 'data/test/early.jsonl')
    git(dir, 'commit', '--quiet', '-m', 'drop it')
    const keyOut = join(await tempDir('gpu-engine-key-'), 'k')
    const { code, err } = await cli(dir, 'promote', '--seal', '--key-out', keyOut)
    expect(code).toBe(0)
    expect(err).toMatch(
      /^SEAL_HISTORY_PLAINTEXT \(data\/test\/early\.jsonl\): git history holds 1 plaintext test file in 2 commits; the seal stands/u,
    )
  })

  it('SEAL_HISTORY_PLAINTEXT: warns about a plaintext test file on a merged branch whose ref is deleted', async () => {
    const dir = await copyOf(fixture)
    git(dir, 'init', '--quiet', '--initial-branch=main')
    git(dir, 'add', '-A')
    git(dir, 'rm', '--quiet', '--cached', 'data/test/main.jsonl')
    git(dir, 'commit', '--quiet', '-m', 'start')
    git(dir, 'checkout', '--quiet', '-b', 'side')
    await cp(join(dir, 'data/test/main.jsonl'), join(dir, 'data/test/early.jsonl'))
    git(dir, 'add', 'data/test/early.jsonl')
    git(dir, 'commit', '--quiet', '-m', 'test set in plaintext')
    git(dir, 'rm', '--quiet', 'data/test/early.jsonl')
    git(dir, 'commit', '--quiet', '-m', 'drop it')
    git(dir, 'checkout', '--quiet', 'main')
    git(dir, 'commit', '--quiet', '--allow-empty', '-m', 'move on')
    git(dir, 'merge', '--quiet', '--no-ff', '-m', 'merge side', 'side')
    git(dir, 'branch', '--quiet', '-D', 'side')
    const keyOut = join(await tempDir('gpu-engine-key-'), 'k')
    const { code, err } = await cli(dir, 'promote', '--seal', '--key-out', keyOut)
    expect(code).toBe(0)
    expect(err).toMatch(
      /^SEAL_HISTORY_PLAINTEXT \(data\/test\/early\.jsonl\): git history holds 1 plaintext test file in 2 commits; the seal stands/u,
    )
  }, 60_000)

  it('SEAL_GENERATOR_FOUND: refuses while the eval file declares a test generator, and writes nothing', async () => {
    const dir = await copyOf(fixture)
    await addTestGenerator(dir)
    const keyPath = join(await tempDir('gpu-engine-key-'), 'k')
    const { code, err } = await cli(dir, 'promote', '--seal', '--key-out', keyPath)
    expect(code).toBe(1)
    expect(err).toMatch(/^SEAL_GENERATOR_FOUND: /u)
    expect(await exists(keyPath)).toBe(false)
    expect(await exists(join(dir, 'data/test/main.jsonl.enc'))).toBe(false)
    expect(await exists(join(dir, PROMOTE_WORKFLOW))).toBe(false)
  })

  it('SEAL_REFUSED: a sealed package cannot be sealed again', async () => {
    const dir = await copyOf(sealed)
    const { code, err } = await cli(dir, 'promote', '--seal', '--key-out', join(await tempDir('gpu-engine-key-'), 'k'))
    expect(code).toBe(1)
    expect(err).toContain('SEAL_REFUSED: gate.json is already at level 3')
  })
})

describe('a package sealed at level 3', () => {
  it('passes loop, doctor and promote --verify without the key, and they decrypt nothing', async () => {
    const dir = await copyOf(sealed)
    const before = (await examplesRows(dir)).length
    const loop = await cli(dir, 'loop', '--log', 'after the seal')
    expect(loop.err).toBe('')
    expect(loop.code).toBe(0)
    const doctor = await cli(dir, 'doctor')
    expect(doctor.err).toBe('')
    expect(doctor.code).toBe(0)
    expect(doctor.out).toContain('pass  level 3 checks: nothing found')
    const verify = await cli(dir, 'promote', '--verify')
    expect(verify.err).toBe('')
    expect(verify.code).toBe(0)
    expect(await examplesRows(dir)).toHaveLength(before)
    expectClean([loop, doctor, verify].map((result) => `${result.out}\n${result.err}`).join('\n'))
  }, 60_000)

  it('promote fails with PROMOTE_OUTSIDE_CI, then SEAL_KEY_MISSING, and passes with CI=true and the key', async () => {
    const dir = await copyOf(sealed)
    expect((await cli(dir, 'loop')).code).toBe(0)
    const before = (await examplesRows(dir)).length

    setEnv('false', key)
    const outside = await cli(dir, 'promote')
    expect(outside.code).toBe(1)
    expect(outside.err).toMatch(/^PROMOTE_OUTSIDE_CI: /u)

    setEnv('true', '')
    const missing = await cli(dir, 'promote')
    expect(missing.code).toBe(1)
    expect(missing.err).toMatch(/^SEAL_KEY_MISSING: /u)
    expect(await examplesRows(dir)).toHaveLength(before)

    setEnv('true', key)
    const pass = await cli(dir, 'promote')
    expect(pass.err).toBe('')
    expect(pass.code).toBe(0)
    expect(pass.out).toMatch(/^test +main \(16\)$/mu)
    expectClean([outside, missing, pass].map((result) => `${result.out}\n${result.err}`).join('\n'))
    expect(await exists(join(dir, 'data/test/main.jsonl'))).toBe(false)
    const reads = await examplesRows(dir)
    expect(reads).toHaveLength(before + 1)
    expect(reads.at(-1)).toMatchObject({ files: ['data/test/main.jsonl.enc'], examples: 16, outcome: 'ok' })
    const report = parseReport(await readFile(join(dir, 'report.json'), 'utf8'))
    expect(report.level).toBe(3)
    expect(Object.keys(report.data.test)).toEqual(['data/test/main.jsonl.enc'])
    expect(await readFile(join(dir, 'MODEL_CARD.md'), 'utf8')).toContain('Sealed at level 3')

    setEnv('false', '')
    expect((await cli(dir, 'promote', '--verify')).code).toBe(0)
    expect((await cli(dir, 'doctor')).code).toBe(0)
  }, 60_000)

  it.each([
    ['missing', undefined],
    ['at level 2', 2],
  ])(
    'a promotion read from sealed files is level 3 when gate.json was %s',
    async (_what, level) => {
      const dir = await copyOf(sealed)
      const gate = await readJson(join(dir, 'gate.json'))
      if (level === undefined) await rm(join(dir, 'gate.json'))
      else await writeFile(join(dir, 'gate.json'), JSON.stringify({ ...gate, level }))
      expect((await cli(dir, 'loop')).code).toBe(0)
      setEnv('true', key)
      const pass = await cli(dir, 'promote')
      expect(pass.err).toBe('')
      expect(pass.code).toBe(0)
      expect(parseReport(await readFile(join(dir, 'report.json'), 'utf8')).level).toBe(3)
      expect((await readJson(join(dir, 'gate.json'))).level).toBe(3)
      setEnv('false', '')
      const verify = await cli(dir, 'promote', '--verify')
      expect(verify.err).toBe('')
      expect(verify.code).toBe(0)
    },
    60_000,
  )

  it('promote --scan refuses outside CI and without the key, changing nothing, and scans with them', async () => {
    const dir = await copyOf(sealed)
    expect((await cli(dir, 'loop')).code).toBe(0)
    const tries = await readFile(join(dir, 'tries.jsonl'), 'utf8')
    await writeFile(join(dir, 'tries.jsonl'), `${tries}${JSON.stringify({ idea: testInputs[0] })}\n`)

    setEnv('false', key)
    const outside = await cli(dir, 'promote', '--scan')
    expect(outside.code).toBe(1)
    expect(outside.err).toMatch(/^PROMOTE_OUTSIDE_CI: /u)
    setEnv('true', '')
    const missing = await cli(dir, 'promote', '--scan')
    expect(missing.code).toBe(1)
    expect(missing.err).toMatch(/^SEAL_KEY_MISSING: /u)
    expect(await readFile(join(dir, 'tries.jsonl'), 'utf8')).not.toBe(tries)

    setEnv('true', key)
    const scanned = await cli(dir, 'promote', '--scan')
    expect(scanned.code).toBe(3)
    expect(scanned.err).toMatch(/^DATA_TEST_PRINTED: 1 test input appeared in 1 file the promote workflow commits/u)
    expect(await readFile(join(dir, 'tries.jsonl'), 'utf8')).toBe(tries)
    expectClean([outside, missing, scanned].map((result) => `${result.out}\n${result.err}`).join('\n'))
    const clean = await cli(dir, 'promote', '--scan')
    expect(clean.code).toBe(0)
  }, 60_000)

  it('SEAL_KEY_INVALID: a wrong key fails without printing data, and the failed read is counted', async () => {
    const dir = await copyOf(sealed)
    expect((await cli(dir, 'loop')).code).toBe(0)
    const before = (await examplesRows(dir)).length
    const wrong = key.replace(/^./u, (digit) => (digit === '0' ? '1' : '0'))
    setEnv('true', wrong)
    const result = await cli(dir, 'promote')
    expect(result.code).toBe(1)
    expect(result.err).toMatch(/^SEAL_KEY_INVALID \(data\/test\/main\.jsonl\.enc\): the key does not decrypt/u)
    expectClean(`${result.out}\n${result.err}`)
    expect(result.err).not.toContain(wrong)
    const reads = await examplesRows(dir)
    expect(reads).toHaveLength(before + 1)
    expect(reads.at(-1)).toMatchObject({ examples: 0, outcome: 'failed' })
    expect(await exists(join(dir, 'data/test/main.jsonl'))).toBe(false)

    setEnv('true', 'not-a-key')
    const malformed = await cli(dir, 'promote')
    expect(malformed.code).toBe(1)
    expect(malformed.err).toMatch(/^SEAL_KEY_INVALID: GPU_ENGINE_TEST_KEY is not 64 hex characters/u)
    expect(malformed.err).not.toContain('not-a-key')
  }, 60_000)

  const tampers: [string, string, (dir: string) => Promise<void>][] = [
    [
      'a restored plaintext test file',
      'SEAL_PLAINTEXT_FOUND',
      async (dir) => cp(join(fixture, 'data/test/main.jsonl'), join(dir, 'data/test/main.jsonl')),
    ],
    ['a deleted promote workflow', 'SEAL_WORKFLOW_MISSING', (dir) => rm(join(dir, PROMOTE_WORKFLOW))],
    [
      'a lock without the test entry',
      'SEAL_LOCK_INVALID',
      async (dir) => {
        const lock = await readJson(join(dir, 'data.lock.json'))
        delete lock.test
        await writeFile(join(dir, 'data.lock.json'), JSON.stringify(lock))
      },
    ],
    ['a test generator in the eval file', 'SEAL_GENERATOR_FOUND', addTestGenerator],
  ]

  it.each(tampers)('doctor reports %s as %s', async (_what, code, tamper) => {
    const dir = await copyOf(sealed)
    await tamper(dir)
    const result = await cli(dir, 'doctor')
    expect(result.code).toBe(1)
    expect(result.err).toContain(code)
    expectClean(`${result.out}\n${result.err}`)
  })
})

describe('the sealed file format', () => {
  const bytes = new TextEncoder().encode('{"input":"a row","gold":["other","other"]}\n')
  const secret = parseKey('ab'.repeat(32))

  it('opens with the same key and path only', () => {
    const cipher = sealBytes(secret, 'data/test/main.jsonl', bytes)
    expect(new TextDecoder().decode(openSealedBytes(secret, 'data/test/main.jsonl', cipher))).toBe(
      new TextDecoder().decode(bytes),
    )
    expect(openSealedBytes(secret, 'data/test/other.jsonl', cipher)).toBeUndefined()
    expect(openSealedBytes(parseKey('cd'.repeat(32)), 'data/test/main.jsonl', cipher)).toBeUndefined()
    const flipped = Uint8Array.from(cipher)
    flipped[20] = (flipped[20] ?? 0) ^ 1
    expect(openSealedBytes(secret, 'data/test/main.jsonl', flipped)).toBeUndefined()
  })

  it('checks CI before the key and never echoes a malformed key', () => {
    expect(() => sealKey({ [KEY_VARIABLE]: 'ab'.repeat(32) })).toThrow('PROMOTE_OUTSIDE_CI')
    expect(() => sealKey({ CI: 'true' })).toThrow('SEAL_KEY_MISSING')
    expect(() => sealKey({ CI: 'true', [KEY_VARIABLE]: 'secret-words' })).toThrow(
      /^SEAL_KEY_INVALID: GPU_ENGINE_TEST_KEY is not 64 hex characters$/u,
    )
    expect(sealKey({ CI: 'true', [KEY_VARIABLE]: ` ${'AB'.repeat(32)}\n` })).toEqual(secret)
  })
})

describe('the level 3 checks', () => {
  it('SEAL_LOCK_INVALID: a lock without a test entry beside sealed files fails the level 3 checks themselves', async () => {
    const dir = await copyOf(sealed)
    const lock = await readJson(join(dir, 'data.lock.json'))
    delete lock.test
    await writeFile(join(dir, 'data.lock.json'), JSON.stringify(lock))
    const found = await checkSeal(await loadProject(dir))
    expect(found.map((entry) => entry.code)).toEqual(['SEAL_LOCK_INVALID'])
  })
})

/** The shell of the step that scans and commits, with the promote step's outcome filled in. */
function commitStep(): string {
  const lines = promoteWorkflow().split('\n')
  const step = lines.findIndex((line) => line.includes('name: Scan and commit'))
  const run = lines.findIndex((line, index) => index > step && line.trim() === 'run: |')
  const body: string[] = []
  for (const line of lines.slice(run + 1)) {
    if (line.trim() !== '' && !line.startsWith(' '.repeat(10))) break
    body.push(line.slice(10))
  }
  return body.join('\n').replaceAll('${{ steps.promote.outcome }}', 'failure')
}

describe('the promote workflow', () => {
  const outcomes: [number, boolean][] = [
    [0, true],
    [3, true],
    [1, false],
    [2, false],
  ]

  it.each(outcomes)('a scan that exits %i commits: %s', async (scan, commits) => {
    const remote = await tempDir('gpu-engine-remote-')
    git(remote, 'init', '--quiet', '--bare')
    const dir = await tempDir('gpu-engine-workflow-')
    git(dir, 'init', '--quiet', '--initial-branch', 'main')
    await writeFile(join(dir, '.gitignore'), 'node_modules\n')
    await writeFile(join(dir, 'reads.jsonl'), '')
    git(dir, 'add', '-A')
    git(dir, 'commit', '--quiet', '-m', 'base')
    git(dir, 'push', '--quiet', '--set-upstream', remote, 'main')
    const base = git(dir, 'rev-parse', 'HEAD')
    await mkdir(join(dir, 'node_modules/.bin'), { recursive: true })
    const bin = join(dir, 'node_modules/.bin/gpu-engine')
    await writeFile(bin, `#!/bin/sh\necho '{}' >> reads.jsonl\nexit ${scan}\n`)
    await chmod(bin, 0o755)
    const result = spawnSync('bash', ['-c', commitStep()], {
      cwd: dir,
      encoding: 'utf8',
      env: { ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_NOSYSTEM: '1' },
    })
    expect(result.status, result.stderr).toBe(scan)
    expect(git(remote, 'rev-parse', 'main') !== base).toBe(commits)
  })
})
