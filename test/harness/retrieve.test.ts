// The harness with a retrieve head: the table as an input with its own checks and lock entry, scoring against it,
// and one loop through the same commands the other heads use.

import { appendFile, cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { defineEval } from '../../src/define.ts'
import model from '../fixtures/project-retrieve/retrieve.model.ts'
import { checkData, LOCK_FILE, lockText, parseLock, runDataStep } from '../../src/harness/dataset.ts'
import { evaluate } from '../../src/harness/evaluate.ts'
import { runLoop } from '../../src/harness/loop.ts'
import { loadProject } from '../../src/harness/project.ts'
import { runPromote } from '../../src/harness/promote.ts'
import { plan } from '../../src/kit/plan.ts'
import { initWeights } from '../../src/train/trainer.ts'
import { createRandom } from '../../src/kit/rng.ts'
import type { CommandContext, Diagnostic, Project } from '../../src/types.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-retrieve')
const temps: string[] = []

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

function context(lines: string[] = []): CommandContext {
  return {
    command: 'loop',
    dir: '.',
    positionals: [],
    flags: {},
    print: (line) => lines.push(line),
    printError: (line) => lines.push(line),
  }
}

/** A copy of the fixture with its data generated and its lock recorded. */
async function project(): Promise<Project> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-retrieve-'))
  temps.push(dir)
  await cp(fixture, dir, { recursive: true })
  const loaded = await loadProject(dir)
  const step = await runDataStep(context(), loaded)
  expect(step.diagnostics).toEqual([])
  return loaded
}

function codes(found: readonly Diagnostic[]): string[] {
  return found.map((entry) => entry.code)
}

describe('a retrieve package', () => {
  it('loads the parsed table rows with the project', async () => {
    const loaded = await project()
    expect(loaded.table).toHaveLength(12)
    expect(loaded.table?.[0]).toEqual({ id: 'open-file', text: 'open file' })
  })

  it('records the table in data.lock.json under `table`, and a changed table is DATA_HASH_CHANGED', async () => {
    const loaded = await project()
    const lock = parseLock(await readFile(join(loaded.dir, LOCK_FILE), 'utf8'))
    expect(Object.keys(lock ?? {})).toEqual(['train', 'dev', 'test', 'table'])
    expect(lock?.table?.files['data/table.jsonl']?.examples).toBe(12)
    expect(lockText(lock ?? {})).toBe(await readFile(join(loaded.dir, LOCK_FILE), 'utf8'))
    expect(await checkData(context(), loaded)).toEqual([])
    await appendFile(join(loaded.dir, 'data/table.jsonl'), '{"id":"quit","text":"quit app"}\n')
    const found = await checkData(context(), loaded)
    expect(codes(found)).toEqual(['DATA_HASH_CHANGED'])
    expect(found[0]?.message).toContain('data/table.jsonl')
  })

  it('reports DATA_SET_MISSING when the table file is missing, or the eval names none', async () => {
    const loaded = await project()
    await rm(join(loaded.dir, 'data/table.jsonl'))
    expect(codes(await checkData(context(), loaded))).toContain('DATA_SET_MISSING')
    const { table: _, ...evaluation } = loaded.evaluation
    expect(codes(await checkData(context(), { ...loaded, evaluation }))).toContain('DATA_SET_MISSING')
  })

  it('reports DATA_ROW_INVALID for a table row without an id or with a repeated id, by line and count', async () => {
    const loaded = await project()
    await appendFile(join(loaded.dir, 'data/table.jsonl'), '{"text":"no id"}\n{"id":"open-file","text":"again"}\n')
    const found = (await checkData(context(), loaded)).filter((entry) => entry.code === 'DATA_ROW_INVALID')
    expect(found).toHaveLength(1)
    expect(found[0]?.message).toBe(
      'data/table.jsonl: 2 rows are not a JSON { id, text } row with a non-empty string id no earlier row uses (first at line 13)',
    )
  })

  it('reports DATA_LABEL_UNKNOWN for a dev gold id that names no table row, without the id', async () => {
    const loaded = await project()
    const lock = parseLock(await readFile(join(loaded.dir, LOCK_FILE), 'utf8'))
    await writeFile(join(loaded.dir, LOCK_FILE), lockText({ ...lock, dev: undefined }))
    await appendFile(join(loaded.dir, 'data/dev/main.jsonl'), '{"input":"quit now","gold":["quit-app"]}\n')
    const found = await checkData(context(), loaded)
    expect(codes(found)).toEqual(['DATA_LABEL_UNKNOWN'])
    expect(found[0]?.message).toBe(
      'data/dev/main.jsonl: 1 row has a gold id that names no row of the table (first at line 31)',
    )
    expect(JSON.stringify(found)).not.toContain('quit')
  })

  it('reports DATA_ROW_INVALID for gold that is not an array of distinct ids', async () => {
    const loaded = await project()
    const lock = parseLock(await readFile(join(loaded.dir, LOCK_FILE), 'utf8'))
    await writeFile(join(loaded.dir, LOCK_FILE), lockText({ ...lock, dev: undefined }))
    await appendFile(
      join(loaded.dir, 'data/dev/main.jsonl'),
      '{"input":"a","gold":"open-file"}\n{"input":"b","gold":[]}\n{"input":"c","gold":["zoom-in","zoom-in"]}\n',
    )
    expect(codes(await checkData(context(), loaded))).toEqual(['DATA_ROW_INVALID'])
  })

  it('scores the model, the baseline and the oracle against the table, the oracle at 1', async () => {
    const loaded = await project()
    const modelPlan = plan(loaded.model)
    const step = await runDataStep(context(), loaded)
    const table = evaluate(loaded, initWeights(modelPlan, createRandom(1)), step.examples.dev)
    expect(table.main?.oracle).toBe(1)
    expect(table.main?.baselines.overlap).toBeGreaterThan(0.9)
    expect(table.main?.examples).toBe(30)
    expect(() =>
      evaluate({ ...loaded, table: undefined }, initWeights(modelPlan, createRandom(1)), step.examples.dev),
    ).toThrow('RUN_TABLE_MISSING')
  })

  it('runs `loop` the way the other heads do: trains, scores dev and appends one try', async () => {
    const loaded = await project()
    const lines: string[] = []
    const code = await runLoop({ ...context(lines), dir: loaded.dir, flags: { log: 'retrieve fixture' } })
    expect(lines.join('\n')).toContain('baseline overlap')
    expect(code).toBe(0)
    const tries = (await readFile(join(loaded.dir, 'tries.jsonl'), 'utf8')).trim().split('\n')
    expect(tries).toHaveLength(1)
    const row: unknown = JSON.parse(tries[0] ?? '{}')
    expect(row).toMatchObject({ idea: 'retrieve fixture', gate: 'pass' })
    // Measured: dev 1.000 on 30 rows after 0.4 s, level with the overlap baseline.
    expect(row).toMatchObject({ devScore: 1 })

    const misses: string[] = []
    expect(await runLoop({ ...context(misses), dir: loaded.dir, flags: { fail: true } })).toBe(0)
    expect(misses.at(-1)).toMatch(/^\d+ dev miss(es)?$/u)
    expect(misses.at(-1)).toBe(`${misses.length - 1} dev ${misses.length === 2 ? 'miss' : 'misses'}`)
    for (const line of misses.slice(0, -1)) expect(line).toMatch(/^dev main row \d+: input ".*" expected "/u)
  }, 60_000)

  it('PROMOTE_CANDIDATE_STALE: a table edited after `loop`, with its lock entry deleted, leaves the candidate stale', async () => {
    const loaded = await project()
    expect(await runLoop({ ...context(), dir: loaded.dir })).toBe(0)
    const candidate: unknown = JSON.parse(await readFile(join(loaded.dir, '.gpu-engine/candidate.json'), 'utf8'))
    expect(candidate).toMatchObject({ data: { table: { 'data/table.jsonl': expect.any(String) } } })

    const tablePath = join(loaded.dir, 'data/table.jsonl')
    const text = await readFile(tablePath, 'utf8')
    await writeFile(tablePath, text.replace('"text":"open file"', '"text":"open a file"'))
    const lock = parseLock(await readFile(join(loaded.dir, LOCK_FILE), 'utf8'))
    const { table: _table, ...rest } = lock ?? {}
    await writeFile(join(loaded.dir, LOCK_FILE), lockText(rest))

    const flags = { fail: true }
    await expect(runLoop({ ...context(), dir: loaded.dir, flags })).rejects.toThrow('the table data changed')
    await expect(runPromote({ ...context(), command: 'promote', dir: loaded.dir })).rejects.toThrow(
      'PROMOTE_CANDIDATE_STALE',
    )
    const reads = await readFile(join(loaded.dir, 'reads.jsonl'), 'utf8')
    expect(reads).not.toContain('"kind":"examples"')
  }, 60_000)
})

describe('defineEval with a table', () => {
  it('throws DEFINE_SET_FOLDER for a table inside a set folder', () => {
    const evaluation = {
      sets: {
        train: 'data/train/*.jsonl',
        dev: 'data/dev/*.jsonl',
        test: { kind: 'sealed', path: 'data/test/*.jsonl' },
      },
      data: { seed: 1, minSize: { train: 1, dev: 1, test: 1 } },
      train: { seeds: [1], epochs: 1, batch: 1, learningRate: 0.1, warmup: 0, budgetSeconds: 1, negatives: 1 },
      metric: () => 1,
      baselines: {},
      gate: { floors: 'promoted', noise: 0 },
      parity: { tolerance: 1e-3 },
    } as const
    expect(() => defineEval(model, { ...evaluation, table: 'data/train/table.jsonl' })).toThrow(
      'DEFINE_SET_FOLDER: table',
    )
    expect(defineEval(model, { ...evaluation, table: 'data/table.jsonl' }).table).toBe('data/table.jsonl')
  })
})
