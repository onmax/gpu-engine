import { describe, expect, it } from 'vite-plus/test'
import {
  parseParity,
  parseReport,
  renderModelCard,
  renderResults,
  renderWeightsModule,
  reportText,
} from '../../src/harness/report.ts'
import type { ModelDefinition, ParityFile, Report } from '../../src/types.ts'

const sha = (digit: string) => digit.repeat(64)

const report: Report = {
  name: 'demo',
  date: '2026-11-21T12:00:00.000Z',
  commit: 'abc123',
  definition: '0123456789abcdef',
  weights: { sha256: sha('a'), bytes: 1200, brotliBytes: 900 },
  params: 755,
  macsPerToken: 144,
  train: {
    seeds: [1, 2],
    chosenSeed: 2,
    checkpoint: 'best',
    steps: 180,
    seconds: 4.25,
    devBySeed: { 1: 0.9, 2: 0.95 },
  },
  data: {
    train: { 'data/train/main.jsonl': { sha256: sha('1'), examples: 48 } },
    dev: { 'data/dev/main.jsonl': { sha256: sha('2'), examples: 16 } },
    test: { 'data/test/main.jsonl': { sha256: sha('3'), examples: 16 } },
  },
  dev: { main: { examples: 16, model: 0.95, baselines: { rules: 0.875 }, oracle: 1 } },
  test: { main: { examples: 16, model: 0.9375, baselines: { rules: 0.8125 }, oracle: 1 } },
  gate: [
    { name: 'floor dev main', pass: true, detail: 'model 0.950, nothing promoted yet' },
    {
      name: 'budget bytes',
      pass: false,
      detail: 'weights 900 Brotli bytes <= budgets.brotliBytes 800',
      code: 'BUDGET_BYTES_EXCEEDED',
    },
  ],
  testReads: 3,
  level: 2,
}

/** The quantization of the definition the card is rendered for. */
const int6: Pick<ModelDefinition, 'quant'> = { quant: { kind: 'int6', qatFrom: 0.7 } }

const parity: ParityFile = {
  date: '2026-11-22T08:00:00.000Z',
  weights: sha('a'),
  adapter: 'llvmpipe (LLVM 17.0.6, 256 bits)',
  tolerance: 0.001,
  fixtures: 20,
  trainerCpu: 'identical',
  maxDifference: 0.000_012,
  decodeDiffers: 0,
  realGpu: 'not run',
}

describe('renderModelCard', () => {
  it('states the level and the test read count, and that parity has not run until parity.json exists', () => {
    const card = renderModelCard(report, null, int6)
    expect(card).toContain(
      'Sealed at level 2 (counted reads). The test set has been read 3 times, counted in `reads.jsonl`',
    )
    expect(card).toContain('Parity has not run for these weights. Run `gpu-engine parity`')
    expect(renderModelCard({ ...report, testReads: 1 }, null, int6)).toContain('has been read 1 time,')
  })

  it('puts the model, each baseline and the oracle in one table per split, aggregates only', () => {
    const card = renderModelCard(report, null, int6)
    expect(card).toContain(
      [
        '| test           | main (16) |',
        '| -------------- | --------- |',
        '| model          | 0.938     |',
        '| baseline rules | 0.813     |',
        '| oracle         | 1.000     |',
      ].join('\n'),
    )
    expect(card).toContain('| dev            | main (16) |')
    expect(card).toContain(
      '- FAIL budget bytes: weights 900 Brotli bytes <= budgets.brotliBytes 800 (`BUDGET_BYTES_EXCEEDED`)',
    )
    expect(card).toContain('| 2 (chosen) | 0.950          |')
  })

  it('names the adapter and says the figures come from a software adapter, with real GPU and browser runs not run', () => {
    const card = renderModelCard(report, parity, int6)
    expect(card).not.toContain('Parity has not run')
    expect(card).toContain('the WebGPU adapter `llvmpipe (LLVM 17.0.6, 256 bits)`, a software adapter (llvmpipe)')
    expect(card).toContain(
      'largest logit difference 1.20e-5 (tolerance 1.00e-3), decoded results differ on 0 of 20 fixtures',
    )
    expect(card).toContain('- Parity and speed figures here are from a software adapter (llvmpipe), not a GPU.')
    expect(card).toContain('- Real GPU: not run.')
    expect(card).toContain('- Real browser: not run.')
  })

  it('names the software rasterizer from the adapter name that Dawn reports on lavapipe', () => {
    const adapter = 'mesa software llvmpipe: Mesa 25.2.8 (LLVM 20.1.2)'
    const card = renderModelCard(report, { ...parity, adapter }, int6)
    expect(card).toContain(`the WebGPU adapter \`${adapter}\`, a software adapter (llvmpipe)`)
    expect(card).toContain('- Parity and speed figures here are from a software adapter (llvmpipe), not a GPU.')
    const unnamed = renderModelCard(report, { ...parity, adapter: 'Example software renderer' }, int6)
    expect(unnamed).toContain('- Parity and speed figures here are from a software adapter, not a GPU.')
  })

  it('does not call a hardware adapter a software one', () => {
    const card = renderModelCard(
      report,
      { ...parity, adapter: 'Example GPU 9000', realGpu: 'run on Example GPU 9000' },
      int6,
    )
    expect(card).not.toContain('software adapter')
    expect(card).toContain('- Real GPU: run on Example GPU 9000.')
  })

  it('names the weights the scores come from: int6 with quant, float32 without', () => {
    expect(renderModelCard(report, null, int6)).toContain('The model on its int6 weights, each baseline')
    const card = renderModelCard(report, null, {})
    expect(card).toContain('The model on its float32 weights, each baseline')
    expect(card).not.toContain('int6')
  })

  it('is pure: the same report and parity file give the same bytes', () => {
    expect(renderModelCard(structuredClone(report), structuredClone(parity), int6)).toBe(
      renderModelCard(report, parity, int6),
    )
    expect(renderResults(structuredClone(report))).toBe(renderResults(report))
  })

  it('escapes a pipe in a set name so the table keeps its columns', () => {
    const piped = { ...report, dev: { 'a|b': { examples: 2, model: 1, baselines: {}, oracle: 1 } } }
    expect(renderModelCard(piped, null, int6)).toMatch(/^\| dev +\| a\\\|b \(2\) \|$/mu)
  })
})

describe('renderResults', () => {
  it('holds the two score tables and the gate', () => {
    const results = renderResults(report)
    expect(results).toMatch(/^# demo results\n/u)
    expect(results).toContain('## dev\n\n| dev ')
    expect(results).toContain('## test\n\n| test ')
    expect(results).toContain('- pass floor dev main: model 0.950, nothing promoted yet')
  })
})

describe('renderWeightsModule', () => {
  it('exports the weights file as lowercase hex', () => {
    const module = renderWeightsModule('demo', sha('a'), new Uint8Array([71, 80, 69, 87]))
    expect(module).toContain("export const weightsHex =\n  '47504557'\n")
    expect(module).toContain(`SHA-256 ${sha('a')}`)
  })
})

describe('parseReport', () => {
  it('reads back what promote writes', () => {
    expect(parseReport(reportText(report))).toEqual(report)
  })

  it.each([
    ['not JSON', 'the file (not JSON)'],
    [JSON.stringify({ ...report, level: 4 }), 'level'],
    [JSON.stringify({ ...report, testReads: -1 }), 'testReads'],
    [JSON.stringify({ ...report, weights: { ...report.weights, bytes: '1' } }), 'weights.bytes'],
    [JSON.stringify({ ...report, test: { main: { examples: 1, model: 'x' } } }), 'test.main.model'],
    [
      JSON.stringify({ ...report, data: { ...report.data, dev: { f: { sha256: 'x', examples: 1 } } } }),
      'data.dev.f.sha256',
    ],
    [JSON.stringify({ ...report, gate: [{ name: 'x', pass: true, detail: 'y', code: 'NOT_A_CODE' }] }), 'gate[0].code'],
  ])('refuses %s with VERIFY_REPORT_INVALID naming %s', (text, field) => {
    expect(() => parseReport(text)).toThrow(
      `VERIFY_REPORT_INVALID: report.json: ${field} is missing or has the wrong type`,
    )
  })
})

describe('parseParity', () => {
  it('reads a parity file and refuses anything else', () => {
    expect(parseParity(JSON.stringify(parity))).toEqual(parity)
    // A file written when parity still recorded a browser run reads, and the field is dropped.
    expect(parseParity(JSON.stringify({ ...parity, realBrowser: 'not run' }))).toEqual(parity)
    expect(parseParity(JSON.stringify({ ...parity, trainerCpu: 'close' }))).toBeNull()
    expect(parseParity('{')).toBeNull()
  })
})
