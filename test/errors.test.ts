import { describe, expect, it } from 'vite-plus/test'
import { diagnostic, diagnostics, engineError, formatDiagnostic, GpuEngineError } from '../src/errors.ts'

describe('diagnostic registry', () => {
  it.each(Object.entries(diagnostics))('%s is named <PREFIX>_<WHAT_FAILED> with a why and a fix', (code, text) => {
    expect(code).toMatch(/^[A-Z]+_[A-Z][A-Z_]*[A-Z]$/)
    expect(text.why.trim()).not.toBe('')
    expect(text.fix.trim()).not.toBe('')
  })
})

describe('diagnostic', () => {
  it('fills why and fix from the registry and keeps the location', () => {
    expect(diagnostic('DATA_SET_MISSING', 'data/dev/ has no files', { file: 'data/dev' })).toEqual({
      code: 'DATA_SET_MISSING',
      message: 'data/dev/ has no files',
      why: diagnostics.DATA_SET_MISSING.why,
      fix: diagnostics.DATA_SET_MISSING.fix,
      file: 'data/dev',
    })
  })

  it('formats code, location, message, why and fix', () => {
    const text = formatDiagnostic(diagnostic('DATA_TEST_READ', 'test folder referenced', { file: 'src/x.ts', line: 3 }))
    expect(text).toBe(
      `DATA_TEST_READ (src/x.ts:3): test folder referenced\n  why: ${diagnostics.DATA_TEST_READ.why}\n  fix: ${diagnostics.DATA_TEST_READ.fix}`,
    )
  })
})

describe('GpuEngineError', () => {
  it('carries the diagnostic and its code', () => {
    const error = engineError('DEFINE_NET_ORDER', 'embed is second')
    expect(error).toBeInstanceOf(GpuEngineError)
    expect(error).toBeInstanceOf(Error)
    expect(error.code).toBe('DEFINE_NET_ORDER')
    expect(error.message).toBe('DEFINE_NET_ORDER: embed is second')
    expect(error.diagnostic.fix).toBe(diagnostics.DEFINE_NET_ORDER.fix)
  })
})
