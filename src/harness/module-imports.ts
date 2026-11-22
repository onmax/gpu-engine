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

/** The end of a quoted string or a template's text part that starts at `at`, after its closing quote. */
function skipQuoted(text: string, at: number, quote: string): { end: number; closed: boolean } {
  let index = at
  while (index < text.length) {
    const char = text[index]
    if (char === '\\') index += 2
    else if (char === quote) return { end: index + 1, closed: true }
    else if (quote === '`' && char === '$' && text[index + 1] === '{') return { end: index + 2, closed: false }
    else if (quote !== '`' && char === '\n') return { end: index, closed: true }
    else index++
  }
  return { end: text.length, closed: true }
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

function regExpAllowed(previous: Token | undefined): boolean {
  if (previous === undefined) return true
  if (previous.kind === 'string') return false
  if (previous.kind === 'name') return BEFORE_EXPRESSION.has(previous.text)
  // A number, the end of a template or a regular expression ends an operand, so a `/` after it divides.
  if (/^\.?\d/u.test(previous.text) || previous.text === 'template' || previous.text === 'regexp') return false
  return previous.text !== ')' && previous.text !== ']'
}

/** Names, punctuators and string values (a template without substitutions counts as a string), in order. */
export function tokenize(text: string): Token[] {
  const tokens: Token[] = []
  // One entry per open template substitution: the depth of `{` inside it.
  const templates: number[] = []
  let index = text.startsWith('#!') ? text.indexOf('\n') + 1 || text.length : 0
  while (index < text.length) {
    const char = text[index] ?? ''
    const next = text[index + 1]
    const space = sticky(SPACE, text, index)
    if (space !== undefined) index += space.length
    else if (char === '/' && next === '/') index = endOf(text, '\n', index + 2, 0)
    else if (char === '/' && next === '*') index = endOf(text, '*/', index + 2, 2)
    else if (char === '/' && regExpAllowed(tokens.at(-1))) {
      const end = skipRegExp(text, index)
      tokens.push({ kind: 'punct', text: 'regexp', at: index, end })
      index = end
    } else if (char === '"' || char === "'") {
      const { end } = skipQuoted(text, index + 1, char)
      tokens.push({ kind: 'string', text: text.slice(index + 1, end - 1), at: index, end })
      index = end
    } else if (char === '`') {
      const { end, closed } = skipQuoted(text, index + 1, '`')
      if (closed) tokens.push({ kind: 'string', text: text.slice(index + 1, end - 1), at: index, end })
      else templates.push(0)
      index = end
    } else if (char === '}' && templates.at(-1) === 0) {
      templates.pop()
      // The rest of the template after a substitution is text; a template with substitutions is no specifier.
      const { end, closed } = skipQuoted(text, index + 1, '`')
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
