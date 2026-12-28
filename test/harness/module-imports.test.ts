import { describe, expect, it } from 'vite-plus/test'
import { moduleImports, tokenize } from '../../src/harness/module-imports.ts'

describe('moduleImports and skipQuoted', () => {
  it('handles escaped quotes, trailing backslashes and line continuations in single and double strings', () => {
    const source = [
      `const a = 'escaped \\' quote import "fake-1" still inside'`,
      `const b = "escaped \\" quote import 'fake-2' still inside"`,
      `const c = 'ends with escaped slash\\\\'; import 'real-1'`,
      `const d = "ends with escaped slash\\\\"; import "real-2"`,
      `const e = 'continued \\\nimport "fake-3"'; import 'real-3'`,
      `const f = "continued \\\r\nimport 'fake-4'"; import 'real-4'`,
      '',
    ].join('\n')
    expect(moduleImports(source)).toEqual([
      { specifier: 'real-1', line: 3 },
      { specifier: 'real-2', line: 4 },
      { specifier: 'real-3', line: 6 },
      { specifier: 'real-4', line: 8 },
    ])
  })

  it('ends an unclosed single or double string at a bare newline and resumes scanning on the next line', () => {
    const source = [`const broken = 'unclosed string`, `import 'after-newline'`].join('\n')
    expect(moduleImports(source)).toEqual([{ specifier: 'after-newline', line: 2 }])
  })

  it('handles a trailing backslash at EOF without looping or throwing', () => {
    const tokens = tokenize(`const x = 'trailing\\`)
    expect(tokens.at(-1)?.kind).toBe('string')
    const templateTokens = tokenize('const x = `trailing\\')
    expect(templateTokens.at(-1)?.kind).toBe('string')
  })

  it('handles template literals with newlines, escapes, dollar signs, interpolations and nesting', () => {
    const source = [
      'const a = `line one\nimport "fake-1"\nline three`',
      'const b = `escaped \\` import "fake-2" \\` backticks`',
      'const c = `escaped \\${import("fake-3")} and $notInterp`',
      'const d = `continued \\\r\nimport "fake-4"`',
      'const e = `real ${import("real-1")} and nested ${`inner ${import("real-2")} \\`still\\``}`',
      'const f = `tail`; import "real-3"',
      '',
    ].join('\n')
    expect(moduleImports(source)).toEqual([
      { specifier: 'real-1', line: 8 },
      { specifier: 'real-2', line: 8 },
      { specifier: 'real-3', line: 9 },
    ])
  })

  it('keeps cursor state accurate across many short strings and a large hex string', () => {
    const shortStrings = Array.from({ length: 200 }, (_, index) => `const s${index} = 'v${index}'`).join('\n')
    const largeHex = '0123456789abcdef'.repeat(65_536)
    const source = `${shortStrings}\nconst weightsHex = '${largeHex}'\nimport 'after-hex'\n`
    expect(moduleImports(source)).toEqual([{ specifier: 'after-hex', line: 202 }])
  })
})
