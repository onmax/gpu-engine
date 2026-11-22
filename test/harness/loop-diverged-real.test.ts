// `gpu-engine loop` after a real divergence (SPEC.md sections 5 and 6), with the real trainer. One batch per epoch and
// a huge learning rate: the first epoch's checkpoint has finite weights, the next step's loss is not finite and the
// weights after it are NaN, so the seed's last usable checkpoint is the first one.

import { cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { decode } from '../../src/kit/weights.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gpu-engine loop after a real divergence', () => {
  it('writes the candidate and both checkpoints from finite weights, and logs the divergence', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-diverged-real-'))
    temps.push(dir)
    await cp(fixture, dir, { recursive: true })
    const evalFile = join(dir, 'tag.eval.ts')
    const source = await readFile(evalFile, 'utf8')
    const options = 'batch: 8, learningRate: 0.02, warmup: 0.1'
    expect(source).toContain(options)
    await writeFile(evalFile, source.replace(options, 'batch: 1000, learningRate: 1e21, warmup: 0'))
    const out: string[] = []
    const err: string[] = []
    await main(['loop', '--log', 'too fast'], {
      cwd: dir,
      print: (line) => out.push(line),
      printError: (line) => err.push(line),
    })
    expect(err).toEqual([])
    expect(out.filter((line) => line.startsWith('note: '))).toEqual([
      'note: training diverged on seed 1 at step 1 (the loss stopped being finite; checkpoints with non-finite weights were not scored); lower train.learningRate or raise train.warmup',
    ])
    const [row] = (await readFile(join(dir, 'tries.jsonl'), 'utf8')).split('\n')
    expect(JSON.parse(row ?? '')).toMatchObject({ idea: 'too fast', diverged: { '1': 1 } })
    const candidate = JSON.parse(await readFile(join(dir, '.gpu-engine/candidate.json'), 'utf8'))
    expect(candidate).toMatchObject({ seed: 1, checkpoint: 'last', steps: 2 })
    for (const file of ['candidate.bin', 'checkpoints/seed-1-best.bin', 'checkpoints/seed-1-last.bin']) {
      expect(decode(await readFile(join(dir, '.gpu-engine', file))).tensors.length, file).toBeGreaterThan(0)
    }
  })
})
