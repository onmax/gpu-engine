import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { appendTry, checkTriesRow, markLastTry, readTries, TRIES_KEYS } from '../../src/harness/tries.ts'
import type { TriesRow } from '../../src/types.ts'

const row: TriesRow = {
  at: '2026-11-21T12:00:00.000Z',
  commit: 'none',
  dirty: false,
  idea: 'hidden 12',
  status: null,
  definition: 'cd4d7b1510f7966e',
  seeds: [1, 2],
  dev: { main: 0.9 },
  devScore: 0.9,
  devSpread: 0.02,
  brotliBytes: 900,
  macsPerToken: 144,
  trainSeconds: 1.5,
  gate: 'pass',
}

const temps: string[] = []

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-tries-'))
  temps.push(dir)
  return dir
}

async function lines(dir: string): Promise<string[]> {
  try {
    return (await readFile(join(dir, 'tries.jsonl'), 'utf8')).split('\n').filter((line) => line !== '')
  } catch {
    return []
  }
}

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('tries.jsonl', () => {
  it('appends one row per try with the closed key list in order', async () => {
    const dir = await tempDir()
    const shuffled = Object.fromEntries(Object.entries(row).toReversed())
    checkTriesRow(shuffled)
    await appendTry({ dir }, shuffled)
    await appendTry({ dir }, { ...row, status: 'kept' })
    const written = await lines(dir)
    expect(written).toHaveLength(2)
    const first: unknown = JSON.parse(written[0] ?? '')
    expect(typeof first === 'object' && first !== null ? Object.keys(first) : []).toEqual([...TRIES_KEYS])
    expect(first).toEqual(row)
  })

  it('starts a new line after a last row without a line break and keeps its bytes', async () => {
    const dir = await tempDir()
    const first = JSON.stringify(row)
    await writeFile(join(dir, 'tries.jsonl'), first)
    expect(await readTries({ dir })).toEqual([row])
    const next = { ...row, idea: 'hidden 16' }
    await appendTry({ dir }, next)
    expect(await readTries({ dir })).toEqual([row, next])
    await appendTry({ dir }, row)
    const text = await readFile(join(dir, 'tries.jsonl'), 'utf8')
    expect(text.split('\n')).toEqual([first, JSON.stringify(next), first, ''])
    expect(await markLastTry({ dir }, 'kept')).toEqual({ ...row, status: 'kept' })
    expect(await readTries({ dir })).toEqual([row, next, { ...row, status: 'kept' }])
  })

  it('adds no blank line to a log that ends with a line break or is empty', async () => {
    const dir = await tempDir()
    await writeFile(join(dir, 'tries.jsonl'), '')
    await appendTry({ dir }, row)
    await appendTry({ dir }, row)
    const line = JSON.stringify(row)
    expect(await readFile(join(dir, 'tries.jsonl'), 'utf8')).toBe(`${line}\n${line}\n`)
  })

  it('keeps a half-written last line on its own line, where it is still PROJECT_STATE_INVALID', async () => {
    const dir = await tempDir()
    await writeFile(join(dir, 'tries.jsonl'), `${JSON.stringify(row)}\n{"at":"2026-11-2`)
    await appendTry({ dir }, row)
    await expect(readTries({ dir })).rejects.toThrow(
      'PROJECT_STATE_INVALID: line 2 of tries.jsonl is not a tries row: it is not JSON',
    )
  })

  it('keeps every row of appends that run at once', async () => {
    const dir = await tempDir()
    await writeFile(join(dir, 'tries.jsonl'), JSON.stringify(row))
    const ideas = Array.from({ length: 8 }, (_, index) => `hidden ${index}`)
    await Promise.all(ideas.map((idea) => appendTry({ dir }, { ...row, idea })))
    const read = await readTries({ dir })
    expect(read[0]).toEqual(row)
    expect(
      read
        .slice(1)
        .map(({ idea }) => idea)
        .toSorted(),
    ).toEqual(ideas)
  })

  it.each([
    ['a top-level test score', { ...row, testScore: 0.9 }, 'testScore'],
    ['a test set beside dev', { ...row, test: { main: 0.9 } }, 'test'],
    ['a nested test key', { ...row, dev: { main: 0.9, TEST: 0.8 } }, 'dev.TEST'],
  ])('DATA_TEST_PRINTED: refuses %s and writes nothing', async (_name, bad, key) => {
    const dir = await tempDir()
    const append = appendTry({ dir }, bad)
    await expect(append).rejects.toThrow(GpuEngineError)
    await expect(appendTry({ dir }, bad)).rejects.toThrow(
      `DATA_TEST_PRINTED: a tries row may not hold test fields; refused keys: ${key}`,
    )
    expect(await lines(dir)).toEqual([])
  })

  it('refuses a key outside the closed list and a missing key', () => {
    expect(() => checkTriesRow({ ...row, note: 'x' })).toThrow('unknown keys: note')
    const { gate: _gate, ...withoutGate } = row
    expect(() => checkTriesRow(withoutGate)).toThrow('missing keys: gate')
  })

  it('writes the optional diverged key after the closed list, and --mark keeps it', async () => {
    const dir = await tempDir()
    await appendTry({ dir }, { ...row, diverged: { '2': 14 } })
    const [written = ''] = await lines(dir)
    const parsed: unknown = JSON.parse(written)
    expect(typeof parsed === 'object' && parsed !== null ? Object.keys(parsed) : []).toEqual([
      ...TRIES_KEYS,
      'diverged',
    ])
    const marked = await markLastTry({ dir }, 'dropped')
    expect(marked.diverged).toEqual({ '2': 14 })
    expect(JSON.parse((await lines(dir))[0] ?? '')).toEqual({ ...row, status: 'dropped', diverged: { '2': 14 } })
  })

  it('--mark sets a null status of the last row once and keeps every other byte', async () => {
    const dir = await tempDir()
    await appendTry({ dir }, row)
    await appendTry({ dir }, { ...row, idea: 'hidden 16' })
    const before = await lines(dir)
    expect(await markLastTry({ dir }, 'dropped')).toEqual({ ...row, idea: 'hidden 16', status: 'dropped' })
    const after = await lines(dir)
    expect(after[0]).toBe(before[0])
    expect(after[1]).toBe(before[1]?.replace('"status":null', '"status":"dropped"'))
    expect((await readFile(join(dir, 'tries.jsonl'), 'utf8')).endsWith('}\n')).toBe(true)
    await expect(markLastTry({ dir }, 'kept')).rejects.toThrow(
      'CLI_FLAG_INVALID: the last try is already marked dropped; --mark sets a status once',
    )
    expect(await lines(dir)).toEqual(after)
  })

  it('--mark refuses a log without a try', async () => {
    const dir = await tempDir()
    await expect(markLastTry({ dir }, 'kept')).rejects.toThrow('CLI_FLAG_INVALID: --mark needs a try to mark')
    await writeFile(join(dir, 'tries.jsonl'), '\n')
    await expect(markLastTry({ dir }, 'kept')).rejects.toThrow('CLI_FLAG_INVALID: --mark needs a try to mark')
  })
})
