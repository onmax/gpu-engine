// The module specifiers a JavaScript file loads, for the ship check that a shipped module imports nothing (SPEC.md
// section 6, Ship). A small tokenizer, not a parser: it skips comments, strings, template text and regular expression
// literals, so text that only looks like an import is never reported, and it reads minified code, where a statement
// starts after `;` or `}` instead of at the start of a line.

/** One loaded module: its specifier and the 1-based line of the statement or call that loads it. */
export interface ModuleImport {
  readonly specifier: string
  readonly line: number
}

/**
 * One token: a name, a string value (its text without the quotes), or a punctuator. A regular expression literal is the
 * punctuator `regexp`, and the text of a template after a substitution is the punctuator `template`. `at` and `end` are
 * its offsets in the source.
 */
export interface Token {
  readonly kind: 'name' | 'string' | 'punct'
  readonly text: string
  readonly at: number
  readonly end: number
}

const NAME = /[\p{ID_Start}$_\\][\p{ID_Continue}$\\]*/uy
const NUMBER = /(?:\d|\.\d)[\p{ID_Continue}.]*/uy
const SPACE = /\s+/uy
const LINE_END = /[\n\r\u2028\u2029]/gu
const LINE_BREAK = /[\n\r\u2028\u2029]/u
/** Names after which a `/` starts a regular expression, not a division. */
const BEFORE_EXPRESSION = new Set([
  'await',
  'case',
  'delete',
  'do',
  'else',
  'in',
  'instanceof',
  'new',
  'of',
  'return',
  'throw',
  'typeof',
  'void',
  'yield',
])

function sticky(pattern: RegExp, text: string, at: number): string | undefined {
  pattern.lastIndex = at
  return pattern.exec(text)?.[0]
}

interface QuoteCursor {
  slash: number
  newline: number
  interp: number
}

function advance(text: string, needle: string, current: number, from: number): number {
  if (current === -1 || current >= from) return current
  return text.indexOf(needle, from)
}

/** The end of a quoted string or a template's text part that starts at `at`, after its closing quote. */
function skipQuoted(text: string, at: number, quote: string, cursor: QuoteCursor): { end: number; closed: boolean } {
  const length = text.length
  let index = at
  let nextQuote = text.indexOf(quote, index)
  if (quote !== '`') {
    while (index < length) {
      if (nextQuote !== -1 && nextQuote < index) nextQuote = text.indexOf(quote, index)
      cursor.slash = advance(text, '\\', cursor.slash, index)
      cursor.newline = advance(text, '\n', cursor.newline, index)
      let next = length
      if (nextQuote !== -1 && nextQuote < next) next = nextQuote
      if (cursor.slash !== -1 && cursor.slash < next) next = cursor.slash
      if (cursor.newline !== -1 && cursor.newline < next) next = cursor.newline
      if (next === length) return { end: length, closed: true }
      if (next === cursor.slash) index = next + (text.startsWith('\r\n', next + 1) ? 3 : 2)
      else if (next === nextQuote) return { end: next + 1, closed: true }
      else return { end: next, closed: true }
    }
    return { end: length, closed: true }
  }
  while (index < length) {
    if (nextQuote !== -1 && nextQuote < index) nextQuote = text.indexOf('`', index)
    cursor.slash = advance(text, '\\', cursor.slash, index)
    cursor.interp = advance(text, '${', cursor.interp, index)
    let next = length
    if (nextQuote !== -1 && nextQuote < next) next = nextQuote
    if (cursor.slash !== -1 && cursor.slash < next) next = cursor.slash
    if (cursor.interp !== -1 && cursor.interp < next) next = cursor.interp
    if (next === length) return { end: length, closed: true }
    if (next === cursor.slash) index = next + (text.startsWith('\r\n', next + 1) ? 3 : 2)
    else if (next === nextQuote) return { end: next + 1, closed: true }
    else return { end: next + 2, closed: false }
  }
  return { end: length, closed: true }
}

/** The end of a regular expression literal that starts at `at` (its opening `/`), after its flags. */
function skipRegExp(text: string, at: number): number {
  let index = at + 1
  let inClass = false
  while (index < text.length && text[index] !== '\n') {
    const char = text[index]
    if (char === '/' && !inClass) return index + 1 + (sticky(NAME, text, index + 1) ?? '').length
    if (char === '[') inClass = true
    else if (char === ']') inClass = false
    index += char === '\\' ? 2 : 1
  }
  return index
}

/** The index `length` past the next `marker` from `from`, or the end of the text when there is none. */
function endOf(text: string, marker: string, from: number, length: number): number {
  const at = text.indexOf(marker, from)
  return at === -1 ? text.length : at + length
}

/** Whether a `/` after the first `end` tokens of `text` starts a regular expression. */
function regExpAllowed(text: string, tokens: readonly Token[], end = tokens.length): boolean {
  const previous = tokens[end - 1]
  if (previous === undefined) return true
  if (previous.kind === 'punct' && (previous.text === '+' || previous.text === '-')) {
    // JavaScript reads a run of adjacent `+` (or `-`) as `++` pairs from the left. A run of even length ends with
    // `++`, which ends an operand (`n++ / 2`) when an operand comes before it on the same line; otherwise, or after a
    // line break, it is a prefix `++`.
    let start = end - 1
    while (start > 0) {
      const token = tokens[start - 1]
      if (token?.kind !== 'punct' || token.text !== previous.text || token.end !== tokens[start]?.at) break
      start -= 1
    }
    if ((end - start) % 2 === 0) {
      const before = tokens[start - 1]
      if (before !== undefined && LINE_BREAK.test(text.slice(before.end, tokens[start]?.at))) return true
      return regExpAllowed(text, tokens, start)
    }
  }
  if (previous.kind === 'string') return false
  // A name after `.` is a property, which ends an operand even when it is a keyword, as in `obj.return / 2`.
  if (previous.kind === 'name') {
    const before = tokens[end - 2]
    return !(before?.kind === 'punct' && before.text === '.') && BEFORE_EXPRESSION.has(previous.text)
  }
  // A number, the end of a template or a regular expression ends an operand, so a `/` after it divides.
  if (/^\.?\d/u.test(previous.text) || previous.text === 'template' || previous.text === 'regexp') return false
  return previous.text !== ')' && previous.text !== ']'
}

/** Names, punctuators and string values in order. Reports the span of each hashbang or line comment. */
export function tokenize(text: string, onLineComment?: (at: number, end: number) => void): Token[] {
  const tokens: Token[] = []
  // One entry per open template substitution: the depth of `{` inside it.
  const templates: number[] = []
  const quoteCursor: QuoteCursor = { slash: -2, newline: -2, interp: -2 }
  let index = 0
  while (index < text.length) {
    const char = text[index] ?? ''
    const next = text[index + 1]
    const space = sticky(SPACE, text, index)
    if (space !== undefined) index += space.length
    else if ((char === '/' && next === '/') || (index === 0 && char === '#' && next === '!')) {
      LINE_END.lastIndex = index + 2
      const end = LINE_END.exec(text)?.index ?? text.length
      onLineComment?.(index, end)
      index = end
    } else if (char === '/' && next === '*') index = endOf(text, '*/', index + 2, 2)
    else if (char === '/' && regExpAllowed(text, tokens)) {
      const end = skipRegExp(text, index)
      tokens.push({ kind: 'punct', text: 'regexp', at: index, end })
      index = end
    } else if (char === '"' || char === "'") {
      const { end } = skipQuoted(text, index + 1, char, quoteCursor)
      tokens.push({ kind: 'string', text: text.slice(index + 1, end - 1), at: index, end })
      index = end
    } else if (char === '`') {
      const { end, closed } = skipQuoted(text, index + 1, '`', quoteCursor)
      if (closed) tokens.push({ kind: 'string', text: text.slice(index + 1, end - 1), at: index, end })
      else templates.push(0)
      index = end
    } else if (char === '}' && templates.at(-1) === 0) {
      templates.pop()
      // The rest of the template after a substitution is text; a template with substitutions is no specifier.
      const { end, closed } = skipQuoted(text, index + 1, '`', quoteCursor)
      if (!closed) templates.push(0)
      tokens.push({ kind: 'punct', text: 'template', at: index, end })
      index = end
    } else {
      const word = sticky(NAME, text, index) ?? sticky(NUMBER, text, index)
      if (word !== undefined) {
        tokens.push({ kind: /^[\d.]/u.test(word) ? 'punct' : 'name', text: word, at: index, end: index + word.length })
        index += word.length
        continue
      }
      const punct = text.startsWith('...', index) ? '...' : char
      if (templates.length > 0 && punct === '{') templates[templates.length - 1] = (templates.at(-1) ?? 0) + 1
      if (templates.length > 0 && punct === '}') templates[templates.length - 1] = (templates.at(-1) ?? 0) - 1
      tokens.push({ kind: 'punct', text: punct, at: index, end: index + punct.length })
      index += punct.length
    }
  }
  return tokens
}

/** The index after the `{ ... }` that starts at `start`, or -1 when it does not close. */
function afterBraces(tokens: readonly Token[], start: number): number {
  let depth = 0
  for (let index = start; index < tokens.length; index++) {
    const text = tokens[index]?.text
    if (text === '{') depth++
    else if (text === '}' && --depth === 0) return index + 1
  }
  return -1
}

/** The string after `from` at `index`, skipping the import or export clause before it. */
function fromClause(tokens: readonly Token[], index: number): Token | undefined {
  let at = index
  while (at < tokens.length) {
    const token = tokens[at]
    if (token === undefined) return undefined
    if (token.text === '{') {
      at = afterBraces(tokens, at)
      if (at === -1) return undefined
    } else if (token.kind === 'name' && token.text === 'from') {
      const specifier = tokens[at + 1]
      return specifier?.kind === 'string' ? specifier : undefined
    } else if (token.text === '*' || token.text === ',' || token.kind === 'name') at++
    else return undefined
  }
  return undefined
}

/** The string argument of a call whose `(` is at `index`: `import('x')` or `require('x')`. */
function callArgument(tokens: readonly Token[], index: number): Token | undefined {
  const specifier = tokens[index + 1]
  return tokens[index]?.text === '(' && specifier?.kind === 'string' ? specifier : undefined
}

/**
 * Every module `text` loads: static `import`, `export ... from`, `import('x')` and `require('x')` with a string
 * specifier, in order. A property such as `a.import` or `{ require: 1 }` is not a load.
 */
export function moduleImports(text: string): ModuleImport[] {
  const tokens = tokenize(text)
  const found: ModuleImport[] = []
  for (const [index, token] of tokens.entries()) {
    if (token.kind !== 'name' || (token.text !== 'import' && token.text !== 'export' && token.text !== 'require')) {
      continue
    }
    const previous = tokens[index - 1]?.text
    if (previous === '.') continue
    const next = tokens[index + 1]
    let specifier: Token | undefined
    if (token.text === 'require') specifier = callArgument(tokens, index + 1)
    else if (token.text === 'import' && next?.text === '(') specifier = callArgument(tokens, index + 1)
    else if (token.text === 'import' && next?.kind === 'string') specifier = next
    else if (
      next !== undefined &&
      (next.text === '{' || next.text === '*' || next.text === 'type' || token.text === 'import')
    ) {
      specifier = fromClause(tokens, index + 1)
    }
    if (specifier !== undefined) {
      found.push({ specifier: specifier.text, line: text.slice(0, token.at).split('\n').length })
    }
  }
  return found
}
