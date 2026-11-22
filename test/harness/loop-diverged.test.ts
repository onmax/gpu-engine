// `gpu-engine loop` reports a seed that diverged (SPEC.md section 6, Loop): one note line and `diverged` in the try.
// The trainer is wrapped so one seed reports a divergence; test/train/trainer.test.ts makes a real one.

import { cp, mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'

vi.mock('../../src/train/trainer.ts', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../src/train/trainer.ts')>()
  const train: typeof actual.train = async (...args) => {
    const result = await actual.train(...args)
    return { ...result, runs: result.runs.map((run) => ({ ...run, divergedAt: 3 })) }
  }
  return { ...actual, train }
})

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gpu-engine loop after a divergence', () => {
  it('prints one note naming the seed and step, records them in the try and still writes the candidate', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-diverged-'))
    temps.push(dir)
    await cp(fixture, dir, { recursive: true })
    const out: string[] = []
    const err: string[] = []
    const code = await main(['loop', '--log', 'too fast'], {
      cwd: dir,
      print: (line) => out.push(line),
      printError: (line) => err.push(line),
    })
    expect(code, err.join('\n')).toBe(0)
    expect(out.filter((line) => line.startsWith('note: '))).toEqual([
      'note: training diverged on seed 1 at step 3 (the loss stopped being finite; checkpoints with non-finite weights were not scored); lower train.learningRate or raise train.warmup',
    ])
    const [row] = (await readFile(join(dir, 'tries.jsonl'), 'utf8')).split('\n')
    expect(JSON.parse(row ?? '')).toMatchObject({ idea: 'too fast', diverged: { '1': 3 } })
    expect((await readFile(join(dir, '.gpu-engine/candidate.bin'))).byteLength).toBeGreaterThan(0)
  })
})
