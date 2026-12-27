// Build-only transform that minifies `/* wgsl */` template literals when packing `dist/`.
// Strips `//` comments, blank lines, leading indentation and redundant spaces while preserving line breaks between
// statements, spaces between adjacent identifier/keyword tokens, and every `${...}` interpolation.

const WGSL_TAG = /\/\*\s*wgsl\s*\*\/\s*`/gu
const WGSL_FILES = /[\\/]src[\\/](?:layers|heads|kit)[\\/][^\\/]+\.ts$/u

function isWordChar(char: string): boolean {
  return (char >= 'a' && char <= 'z') || (char >= 'A' && char <= 'Z') || (char >= '0' && char <= '9') || char === '_'
}

/** Pairs of characters that would merge into a different WGSL token or comment if a space between them were removed. */
function mergesTokens(left: string, right: string): boolean {
  if (isWordChar(left) && isWordChar(right)) return true
  if (left === '/' && (right === '/' || right === '*')) return true
  if (left === '*' && (right === '/' || right === '=')) return true
  if (left === '-' && (right === '-' || right === '>' || right === '=')) return true
  if (left === '+' && (right === '+' || right === '=')) return true
  if (left === '<' && (right === '<' || right === '=')) return true
  if (left === '>' && (right === '>' || right === '=')) return true
  if (left === '=' && right === '=') return true
  if (left === '!' && right === '=') return true
  if (left === '&' && (right === '&' || right === '=')) return true
  if (left === '|' && (right === '|' || right === '=')) return true
  if (left === '%' && right === '=') return true
  if (left === '^' && right === '=') return true
  return false
}

/** Minifies one WGSL snippet line by line, keeping newlines between statements and token boundaries intact. */
export function minifyWgsl(wgsl: string): string {
  const lines: string[] = []
  for (const raw of wgsl.split('\n')) {
    const comment = raw.indexOf('//')
    const bare = (comment === -1 ? raw : raw.slice(0, comment)).trim()
    if (bare === '') continue
    const collapsed = bare.replaceAll(/[ \t]+/gu, ' ')
    let out = ''
    for (let i = 0; i < collapsed.length; i++) {
      const char = collapsed[i]!
      if (char === ' ') {
        const left = out.at(-1)
        const right = collapsed[i + 1]
        if (left !== undefined && right !== undefined && mergesTokens(left, right)) out += ' '
      } else {
        out += char
      }
    }
    lines.push(out)
  }
  return lines.join('\n')
}

/** Advances past a JS string literal starting at `start`, returning the index after the closing quote. */
function skipQuoted(code: string, start: number, quote: string): number {
  let i = start + 1
  while (i < code.length) {
    const char = code[i]
    if (char === '\\') i += 2
    else if (char === quote) return i + 1
    else i++
  }
  return i
}

/** Advances past a JS expression inside `${...}`, starting after `${`, returning the index of the matching `}`. */
function skipExpression(code: string, start: number): number {
  let i = start
  let depth = 1
  while (i < code.length && depth > 0) {
    const char = code[i]
    const next = code[i + 1]
    if (char === "'" || char === '"') {
      i = skipQuoted(code, i, char)
    } else if (char === '`') {
      i = parseTemplateEnd(code, i)
    } else if (char === '/' && next === '/') {
      const nl = code.indexOf('\n', i + 2)
      i = nl === -1 ? code.length : nl + 1
    } else if (char === '/' && next === '*') {
      const end = code.indexOf('*/', i + 2)
      i = end === -1 ? code.length : end + 2
    } else if (char === '{') {
      depth++
      i++
    } else if (char === '}') {
      depth--
      if (depth === 0) return i
      i++
    } else {
      i++
    }
  }
  return -1
}

/** Advances past a nested template literal starting at `` ` ``, returning the index after its closing `` ` ``. */
function parseTemplateEnd(code: string, openTick: number): number {
  let i = openTick + 1
  while (i < code.length) {
    const char = code[i]
    if (char === '\\') i += 2
    else if (char === '`') return i + 1
    else if (char === '$' && code[i + 1] === '{') {
      const close = skipExpression(code, i + 2)
      if (close === -1) return code.length
      i = close + 1
    } else i++
  }
  return i
}

interface ParsedTemplate {
  readonly quasis: readonly string[]
  readonly expressions: readonly string[]
  readonly end: number
}

function parseTemplate(code: string, openTick: number): ParsedTemplate | undefined {
  const quasis: string[] = []
  const expressions: string[] = []
  let quasi = ''
  let i = openTick + 1
  while (i < code.length) {
    const char = code[i]!
    if (char === '\\') {
      quasi += code.slice(i, i + 2)
      i += 2
    } else if (char === '`') {
      quasis.push(quasi)
      return { quasis, expressions, end: i + 1 }
    } else if (char === '$' && code[i + 1] === '{') {
      quasis.push(quasi)
      quasi = ''
      const close = skipExpression(code, i + 2)
      if (close === -1) return undefined
      expressions.push(code.slice(i, close + 1))
      i = close + 1
    } else {
      quasi += char
      i++
    }
  }
  return undefined
}

function expressionToken(index: number): string {
  return `__WGSL_EXPR_${index}__`
}

/** Replaces every `/* wgsl *\/ \`...\`` template literal in `code` with its minified WGSL form. */
export function minifyWgslTemplates(code: string): string {
  WGSL_TAG.lastIndex = 0
  let result = ''
  let last = 0
  for (let match = WGSL_TAG.exec(code); match !== null; match = WGSL_TAG.exec(code)) {
    const openTick = match.index + match[0].length - 1
    const parsed = parseTemplate(code, openTick)
    if (parsed === undefined) continue
    let joined = parsed.quasis[0] ?? ''
    for (let i = 0; i < parsed.expressions.length; i++) {
      joined += expressionToken(i) + (parsed.quasis[i + 1] ?? '')
    }
    let minified = minifyWgsl(joined)
    for (let i = 0; i < parsed.expressions.length; i++) {
      minified = minified.replace(expressionToken(i), () => parsed.expressions[i]!)
    }
    result += `${code.slice(last, match.index)}\`${minified}\``
    last = parsed.end
    WGSL_TAG.lastIndex = parsed.end
  }
  return last === 0 ? code : result + code.slice(last)
}

/** Rolldown/Vite pack plugin that minifies WGSL template literals in `src/{layers,heads,kit}/*.ts`. */
export function wgslMinifyPlugin() {
  return {
    name: 'gpu-engine-minify-wgsl',
    transform(code: string, id: string) {
      if (!WGSL_FILES.test(id) || !code.includes('/* wgsl */')) return null
      const transformed = minifyWgslTemplates(code)
      return transformed === code ? null : { code: transformed, map: null }
    },
  }
}
