import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import {
  brotliSize,
  formatGateLine,
  gateLines,
  gatePasses,
  parseGateFile,
  readGateFile,
} from '../../src/harness/gate.ts'
import type { GateInput } from '../../src/harness/gate.ts'
import { createRandom } from '../../src/kit/rng.ts'
import type { GateLine, PromotedEntry, ScoreTable } from '../../src/types.ts'

function table(scores: Record<string, number>): ScoreTable {
  return Object.fromEntries(
    Object.entries(scores).map(([set, model]) => [set, { examples: 100, model, baselines: { rules: 0.5 }, oracle: 1 }]),
  )
}

function promoted(dev: Record<string, number>, test: Record<string, number> = {}): PromotedEntry {
  return { at: '2026-11-21T00:00:00.000Z', commit: 'abc', weights: 'sha', definition: 'hash', dev, test }
}

/** A candidate inside every budget and at every promoted floor; `change` overrides fields. */
function input(change: Partial<GateInput> = {}): GateInput {
  return {
    noise: 0.05,
    budgets: { brotliBytes: 4_000, macsPerToken: 1_000 },
    promoted: promoted({ main: 0.9, extra: 0.8 }),
    scores: { dev: table({ main: 0.9, extra: 0.8 }) },
    spread: 0.01,
    brotliBytes: 3_000,
    macsPerToken: 500,
    data: { files: 3, changed: [] },
    ...change,
  }
}

function failing(lines: readonly GateLine[]): string[] {
  return lines.filter((line) => !line.pass).map((line) => `${line.code}: ${line.name}: ${line.detail}`)
}

const temps: string[] = []

afterEach(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

describe('gate floors', () => {
  it('passes a candidate at the promoted scores and inside every budget', () => {
    const lines = gateLines(input())
    expect(failing(lines)).toEqual([])
    expect(gatePasses(lines)).toBe(true)
    expect(lines.map((line) => line.name)).toEqual([
      'floor dev main',
      'floor dev extra',
      'budget bytes',
      'budget macs',
      'data',
    ])
  })

  it('passes a score exactly at the floor, promoted minus noise', () => {
    const lines = gateLines(input({ scores: { dev: table({ main: 0.85, extra: 0.75 }) } }))
    expect(failing(lines)).toEqual([])
  })

  it('passes a drop inside the noise', () => {
    expect(gatePasses(gateLines(input({ scores: { dev: table({ main: 0.87, extra: 0.79 }) } })))).toBe(true)
  })

  it('fails a set below the floor with GATE_FLOOR_FAILED and prints the seed spread next to noise', () => {
    const lines = gateLines(input({ scores: { dev: table({ main: 0.849, extra: 0.8 }) } }))
    expect(failing(lines)).toEqual([
      'GATE_FLOOR_FAILED: floor dev main: model 0.849 >= promoted 0.900 - noise = 0.850 (noise 0.050, seed spread 0.010)',
    ])
    expect(gatePasses(lines)).toBe(false)
  })

  it('passes every floor on the first promotion', () => {
    const lines = gateLines(input({ promoted: null, scores: { dev: table({ main: 0.1 }) } }))
    expect(failing(lines)).toEqual([])
    expect(lines[0]?.detail).toBe('model 0.100, nothing promoted yet (noise 0.050, seed spread 0.010)')
  })

  it.each(['constructor', 'prototype', '__proto__'])('validates and enforces the promoted floor for %s', (name) => {
    const gate = parseGateFile(JSON.stringify({ level: 1, promoted: promoted({ [name]: 0.9 }) }))
    expect(Object.hasOwn(gate.promoted?.dev ?? {}, name)).toBe(true)
    const lines = gateLines(input({ promoted: gate.promoted, scores: { dev: table({ [name]: 0.1 }) } }))
    expect(lines).toContainEqual(expect.objectContaining({ name: `floor dev ${name}`, code: 'GATE_FLOOR_FAILED' }))
    expect(gatePasses(lines)).toBe(false)
    const invalidGate = JSON.stringify({ level: 1, promoted: { ...promoted({}), dev: { [name]: 'wrong' } } })
    expect(() => parseGateFile(invalidGate)).toThrow('promoted.dev must map each set to a score')
  })

  it('passes a new set that has no promoted score', () => {
    const lines = gateLines(input({ scores: { dev: table({ main: 0.9, extra: 0.8, fresh: 0.2 }) } }))
    expect(failing(lines)).toEqual([])
  })

  it('fails a promoted set that has no score now', () => {
    expect(failing(gateLines(input({ scores: { dev: table({ main: 0.9 }) } })))).toEqual([
      'GATE_FLOOR_FAILED: floor dev extra: promoted 0.800, but the set has no score now',
    ])
  })

  it('gates the test split against the promoted test scores when it is given', () => {
    const lines = gateLines(
      input({
        promoted: promoted({ main: 0.9 }, { main: 0.88 }),
        scores: { dev: table({ main: 0.9 }), test: table({ main: 0.82 }) },
      }),
    )
    expect(failing(lines)).toEqual([
      'GATE_FLOOR_FAILED: floor test main: model 0.820 >= promoted 0.880 - noise = 0.830 (noise 0.050, seed spread 0.010)',
    ])
  })
})

describe('gate budgets and data', () => {
  it('fails Brotli bytes above budgets.brotliBytes with BUDGET_BYTES_EXCEEDED and passes them at the budget', () => {
    expect(failing(gateLines(input({ brotliBytes: 4_000 })))).toEqual([])
    expect(failing(gateLines(input({ brotliBytes: 4_001 })))).toEqual([
      'BUDGET_BYTES_EXCEEDED: budget bytes: weights 4001 Brotli bytes <= budgets.brotliBytes 4000',
    ])
  })

  it('fails multiply-adds above budgets.macsPerToken', () => {
    expect(failing(gateLines(input({ macsPerToken: 1_001 })))).toEqual([
      'DEFINE_BUDGET_EXCEEDED: budget macs: 1001 multiply-adds per token <= budgets.macsPerToken 1000',
    ])
  })

  it('fails with DATA_HASH_CHANGED when a data file differs from the lock', () => {
    expect(failing(gateLines(input({ data: { files: 3, changed: ['data/dev/main.jsonl'] } })))).toEqual([
      'DATA_HASH_CHANGED: data: 1 of 3 files differ from data.lock.json: data/dev/main.jsonl',
    ])
  })

  it('measures Brotli at quality 11: zeros shrink, random bytes do not', () => {
    const zeros = new Uint8Array(4_096)
    const random = createRandom(7)
    const noise = Uint8Array.from({ length: 4_096 }, () => Math.floor(random() * 256))
    expect(brotliSize(zeros)).toBeLessThan(32)
    expect(brotliSize(noise)).toBeGreaterThan(4_000)
  })

  it('prints pass, FAIL and the code', () => {
    const [line] = failing(gateLines(input({ macsPerToken: 2_000 })))
    expect(line).toBeDefined()
    const formatted = gateLines(input({ macsPerToken: 2_000 })).map(formatGateLine)
    expect(formatted).toContain(
      'FAIL  budget macs: 2000 multiply-adds per token <= budgets.macsPerToken 1000 [DEFINE_BUDGET_EXCEEDED]',
    )
    expect(formatted).toContain('pass  data: 3 files match data.lock.json')
  })
})

describe('gate.json', () => {
  it('reads level 2 with nothing promoted when the package has no gate.json', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-gate-'))
    temps.push(dir)
    expect(await readGateFile({ dir })).toEqual({ level: 2, promoted: null })
    const entry = promoted({ main: 0.9 }, { main: 0.88 })
    await writeFile(join(dir, 'gate.json'), JSON.stringify({ level: 2, promoted: entry }))
    expect(await readGateFile({ dir })).toEqual({ level: 2, promoted: entry })
  })

  it.each([
    ['{', 'not JSON'],
    ['[]', 'not an object'],
    ['{"level":4,"promoted":null}', 'level must be 1, 2 or 3'],
    ['{"level":2,"promoted":1}', 'promoted must be null or an object'],
    [
      '{"level":2,"promoted":{"at":"a","commit":"c","weights":"w","definition":"d","dev":{"main":"x"},"test":{}}}',
      'promoted.dev',
    ],
    ['{"level":2,"promoted":{"at":"a","commit":"c","weights":"w","dev":{},"test":{}}}', 'promoted.definition'],
  ])('reports GATE_FILE_INVALID for %s', (text, reason) => {
    expect(() => parseGateFile(text)).toThrow(`GATE_FILE_INVALID: gate.json: ${reason}`)
  })
})
