import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { appendTry, checkTriesRow, TRIES_KEYS } from '../../src/harness/tries.ts'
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
})
