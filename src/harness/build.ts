// `gpu-engine build`: what a model package ships. `dist/index.mjs` bundles `src/index.ts`, the gpu-engine runtime and
// the promoted weights into one ES module that imports nothing; `dist/index.d.mts` declares its exports with every type
// they use. SPEC.md section 6 (Build).

import { execFile, spawnSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { constants, existsSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { chmod, mkdir, open as openFile, readFile, readlink, realpath, rename, rm, writeFile } from 'node:fs/promises'
import { builtinModules, stripTypeScriptTypes } from 'node:module'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { engineError, GpuEngineError } from '../errors.ts'
import type { CommandContext, Project, TableRow } from '../types.ts'
import { parseTable } from './dataset.ts'
import { brotliSizeAsync } from './gate.ts'
import { readDataBytes } from './io.ts'
import { moduleImports, tokenize } from './module-imports.ts'
import type { Token } from './module-imports.ts'
import { loadProject } from './project.ts'
import { declarations } from './declarations.ts'

/** The module the package ships, and its declarations. */
export const BUILD_MODULE = 'dist/index.mjs'
export const BUILD_DECLARATIONS = 'dist/index.d.mts'
/** The shipped entry, and the module the build writes a retrieve head's table into. */
export const ENTRY_FILE = 'src/index.ts'
export const TABLE_MODULE_FILE = 'src/table.ts'

interface Binding {
  /** The name the imported module exports, or `*` for the whole module. */
  readonly imported: string
  readonly local: string
}

interface ImportRecord {
  readonly specifier: string
  readonly bindings: readonly Binding[]
  /** `export * from`: every named export of the module, resolved when the modules are linked. */
  readonly star: boolean
  /** The name of the function a dynamic `import()` calls, so its module runs on the first call, as in Node. */
  readonly dynamic?: string
}

interface ParsedModule {
  readonly file: string
  readonly body: string
  readonly imports: readonly ImportRecord[]
  /** Exported name to the local name that holds it. */
  readonly exports: ReadonlyMap<string, string>
  /** Each exported name a top-level `let` or a `var` at any depth declares, with its 1-based line. */
  readonly mutable: ReadonlyMap<string, number>
}

interface Edit {
  readonly from: number
  readonly to: number
  readonly text: string
}

const IDENTIFIER = /^[\p{L}_$][\p{L}\p{N}_$]*$/u
const DEFAULT_LOCAL = '__gpuEngineDefault'
const DECLARATION_KEYWORDS = new Set(['const', 'let', 'var'])
/** Names that start a statement, so a declaration list without `;` ends before one on a new line. */
const STATEMENT_START = new Set([
  'async',
  'break',
  'class',
  'const',
  'continue',
  'debugger',
  'do',
  'export',
  'for',
  'function',
  'if',
  'import',
  'let',
  'return',
  'switch',
  'throw',
  'try',
  'var',
  'while',
])
const OPEN = new Set(['(', '[', '{'])
const CLOSE = new Set([')', ']', '}'])

function where(root: string, file: string): string {
  return relative(root, file).split(sep).join('/') || file
}

/** Splits one module into its body without import and export syntax, its imports and its exports. */
export function parseModule(
  file: string,
  source: string,
  root: string = dirname(file),
  installed = false,
): ParsedModule {
  const imports: ImportRecord[] = []
  const exports = new Map<string, string>()
  const edits: Edit[] = []
  // Keep the entire file's comments when a notice may span several lines.
  const stripProse = !installed && !/copyright|licen[cs]e|spdx|@preserve|©/iu.test(source)
  const tokens = tokenize(source, (from, to) => {
    const prose = stripProse && source.startsWith('// ', from)
    if (prose || source.startsWith('#!', from) || source.startsWith('//# sourceMappingURL=', from))
      edits.push({ from, to, text: '' })
  })
  let held = 0
  const fail = (token: Token | undefined, message: string): never => {
    const line = source.slice(0, token?.at ?? 0).split('\n').length
    throw engineError('BUILD_SOURCE_UNSUPPORTED', `${where(root, file)}:${line}: ${message}`, {
      file: where(root, file),
      line,
    })
  }
  const holder = (): string => `__gpuEngineReexport${held++}`
  const at = (index: number): Token | undefined => tokens[index]
  const text = (index: number): string | undefined => tokens[index]?.text

  /** The name or string at `index` (a module export name may be a string), else a failure. */
  const exportName = (index: number): string => {
    const token = at(index)
    if (token === undefined || (token.kind !== 'name' && token.kind !== 'string')) fail(token, 'expected a name')
    return token?.text ?? ''
  }

  /** `{ a, b as c, 'd' as e }` from the `{` at `index`: the pairs and the index after `}`. */
  const braceList = (index: number): { readonly pairs: [string, string][]; readonly next: number } => {
    const found: [string, string][] = []
    let cursor = index + 1
    while (text(cursor) !== '}') {
      if (at(cursor) === undefined) fail(at(index), 'an import or export list does not close')
      if (text(cursor) === 'type' && at(cursor + 1)?.kind === 'name' && text(cursor + 1) !== 'as') {
        fail(at(cursor), 'a `type` specifier is left after stripping types')
      }
      const first = exportName(cursor)
      cursor++
      let second = first
      if (text(cursor) === 'as' && at(cursor)?.kind === 'name') {
        second = exportName(cursor + 1)
        cursor += 2
      }
      found.push([first, second])
      if (text(cursor) === ',') cursor++
      else if (text(cursor) !== '}') fail(at(cursor), 'cannot read this import or export list')
    }
    return { pairs: found, next: cursor + 1 }
  }

  /** The specifier string after `from` at `index`, refusing import attributes, and the index of the statement end. */
  const fromClause = (index: number): { readonly specifier: string; readonly end: number } => {
    if (text(index) !== 'from' || at(index + 1)?.kind !== 'string') fail(at(index), 'expected `from` and a string')
    return specifierEnd(index + 1)
  }

  const specifierEnd = (index: number): { readonly specifier: string; readonly end: number } => {
    const token = at(index)
    const next = at(index + 1)
    if (next?.kind === 'name' && (next.text === 'with' || next.text === 'assert') && text(index + 2) === '{') {
      fail(next, 'an import with attributes cannot be bundled')
    }
    const end = next?.text === ';' ? next.end : (token?.end ?? 0)
    return { specifier: token?.text ?? '', end }
  }

  const local = (name: string, token: Token | undefined): string => {
    if (!IDENTIFIER.test(name)) fail(token, `\`${name}\` is not a name the bundle can bind`)
    return name
  }

  /** Skips an expression from `index` to the `,` or closing bracket at depth 0 (or the statement end). */
  const skipExpression = (index: number, line: boolean): number => {
    let depth = 0
    let cursor = index
    for (; cursor < tokens.length; cursor++) {
      const token = tokens[cursor]
      if (token === undefined) break
      if (OPEN.has(token.text) && token.kind === 'punct') depth++
      else if (CLOSE.has(token.text) && token.kind === 'punct') {
        if (depth === 0) return cursor
        depth--
      } else if (depth === 0 && token.kind === 'punct' && (token.text === ',' || token.text === ';')) return cursor
      else if (line && depth === 0 && token.kind === 'name' && STATEMENT_START.has(token.text) && cursor > index) {
        const previous = tokens[cursor - 1]
        if (previous !== undefined && source.slice(previous.end, token.at).includes('\n')) return cursor
      }
    }
    return cursor
  }

  /** The names a binding pattern at `index` declares, and the index after it. */
  const patternNames = (index: number): { readonly names: string[]; readonly next: number } => {
    const token = at(index)
    if (token?.kind === 'name') return { names: [local(token.text, token)], next: index + 1 }
    const close = token?.text === '[' ? ']' : token?.text === '{' ? '}' : undefined
    if (close === undefined) return fail(token, 'cannot read this exported declaration')
    const names: string[] = []
    let cursor = index + 1
    while (text(cursor) !== close) {
      if (at(cursor) === undefined) fail(token, 'a destructuring pattern does not close')
      if (close === ']' && text(cursor) === ',') {
        cursor++
        continue
      }
      if (text(cursor) === '...') {
        const rest = patternNames(cursor + 1)
        names.push(...rest.names)
        cursor = rest.next
      } else if (close === ']') {
        const element = patternNames(cursor)
        names.push(...element.names)
        cursor = element.next
      } else {
        const key = at(cursor)
        if (key?.text === '[') cursor = skipExpression(cursor + 1, false) + 1
        else cursor++
        if (text(cursor) === ':') {
          const value = patternNames(cursor + 1)
          names.push(...value.names)
          cursor = value.next
        } else if (key?.kind === 'name') names.push(local(key.text, key))
        else fail(key, 'cannot read this destructuring pattern')
      }
      if (text(cursor) === '=') cursor = skipExpression(cursor + 1, false)
      if (text(cursor) === ',') cursor++
      else if (text(cursor) !== close) fail(at(cursor), 'cannot read this destructuring pattern')
    }
    return { names, next: cursor + 1 }
  }

  /**
   * Every name a top-level `let` or a `var` at any depth declares, with its keyword: a `var` in a block is module
   * scope, so a `var` in a function that shares an exported name is refused too. A string or a property key named
   * `let` or `var` declares nothing, so the keyword needs a name or a pattern after it.
   */
  const variables = new Map<string, Token>()
  let depth = 0
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index]
    if (token === undefined) break
    if (token.kind === 'punct') {
      if (OPEN.has(token.text)) depth++
      else if (CLOSE.has(token.text)) depth--
      continue
    }
    const after = at(index + 1)
    if (
      token.kind === 'name' &&
      (token.text === 'var' || (token.text === 'let' && depth === 0)) &&
      text(index - 1) !== '.' &&
      (after?.kind === 'name' || after?.text === '[' || after?.text === '{')
    ) {
      for (let cursor = index + 1; ; cursor++) {
        const pattern = patternNames(cursor)
        for (const name of pattern.names) variables.set(name, token)
        cursor = pattern.next
        if (text(cursor) === '=') cursor = skipExpression(cursor + 1, true)
        if (text(cursor) !== ',') break
      }
      continue
    }
    if (token.kind !== 'name' || (token.text !== 'import' && token.text !== 'export')) continue
    if (text(index - 1) === '.') continue
    const next = at(index + 1)
    if (token.text === 'import' && next?.text === '(') {
      if (installed) {
        const arg = at(index + 2)
        const close = at(index + 3)
        if (
          arg?.kind === 'string' &&
          (arg.text.startsWith('./') || arg.text.startsWith('../')) &&
          close?.text === ')'
        ) {
          const name = holder()
          imports.push({ specifier: arg.text, bindings: [], star: false, dynamic: name })
          edits.push({ from: token.at, to: close.end, text: `Promise.resolve().then(${name})` })
          continue
        }
      }
      fail(token, 'a dynamic `import()` cannot be bundled')
    }
    if (token.text === 'import' && next?.text === '.') continue
    if (depth !== 0 || next === undefined) continue

    if (token.text === 'import') {
      if (next.kind === 'string') {
        const { specifier, end } = specifierEnd(index + 1)
        imports.push({ specifier, bindings: [], star: false })
        edits.push({ from: token.at, to: end, text: '' })
        continue
      }
      const bindings: Binding[] = []
      let cursor = index + 1
      if (at(cursor)?.kind === 'name' && text(cursor) !== 'from') {
        bindings.push({ imported: 'default', local: local(text(cursor) ?? '', at(cursor)) })
        cursor++
        if (text(cursor) === ',') cursor++
      } else if (text(cursor) === 'from' && text(cursor + 1) === 'from') {
        bindings.push({ imported: 'default', local: 'from' })
        cursor++
      }
      if (text(cursor) === '*') {
        if (text(cursor + 1) !== 'as') fail(at(cursor), 'expected `* as name`')
        bindings.push({ imported: '*', local: local(text(cursor + 2) ?? '', at(cursor + 2)) })
        cursor += 3
      } else if (text(cursor) === '{') {
        const list = braceList(cursor)
        for (const [imported, name] of list.pairs) bindings.push({ imported, local: local(name, at(cursor)) })
        cursor = list.next
      }
      const { specifier, end } = fromClause(cursor)
      imports.push({ specifier, bindings, star: false })
      edits.push({ from: token.at, to: end, text: '' })
      continue
    }

    // export
    if (next.text === '{') {
      const list = braceList(index + 1)
      if (text(list.next) === 'from') {
        const { specifier, end } = fromClause(list.next)
        const bindings = list.pairs.map(([imported, exported]) => {
          const name = holder()
          exports.set(exported, name)
          return { imported, local: name }
        })
        imports.push({ specifier, bindings, star: false })
        edits.push({ from: token.at, to: end, text: '' })
      } else {
        for (const [name, exported] of list.pairs) exports.set(exported, local(name, next))
        const end = text(list.next) === ';' ? (at(list.next)?.end ?? 0) : (at(list.next - 1)?.end ?? 0)
        edits.push({ from: token.at, to: end, text: '' })
      }
      continue
    }
    if (next.text === '*') {
      if (text(index + 2) === 'as') {
        const name = holder()
        exports.set(exportName(index + 3), name)
        const { specifier, end } = fromClause(index + 4)
        imports.push({ specifier, bindings: [{ imported: '*', local: name }], star: false })
        edits.push({ from: token.at, to: end, text: '' })
      } else {
        const { specifier, end } = fromClause(index + 2)
        imports.push({ specifier, bindings: [], star: true })
        edits.push({ from: token.at, to: end, text: '' })
      }
      continue
    }
    if (next.text === 'default') {
      let cursor = index + 2
      if (text(cursor) === 'async' && text(cursor + 1) === 'function') cursor++
      const keyword = text(cursor)
      if (keyword === 'function' || keyword === 'class') {
        if (text(cursor + 1) === '*') cursor++
        const name = at(cursor + 1)
        if (name?.kind === 'name' && name.text !== 'extends') {
          exports.set('default', local(name.text, name))
          edits.push({ from: token.at, to: next.end, text: '' })
          continue
        }
      }
      exports.set('default', DEFAULT_LOCAL)
      edits.push({ from: token.at, to: next.end, text: `const ${DEFAULT_LOCAL} =` })
      continue
    }
    if (next.kind === 'name' && DECLARATION_KEYWORDS.has(next.text)) {
      let cursor = index + 2
      for (;;) {
        const pattern = patternNames(cursor)
        for (const name of pattern.names) exports.set(name, name)
        cursor = pattern.next
        if (text(cursor) === '=') cursor = skipExpression(cursor + 1, true)
        if (text(cursor) !== ',') break
        cursor++
      }
      edits.push({ from: token.at, to: next.at, text: '' })
      continue
    }
    let cursor = index + 1
    if (text(cursor) === 'async') cursor++
    if (text(cursor) === 'function' || text(cursor) === 'class') {
      if (text(cursor + 1) === '*') cursor++
      const name = at(cursor + 1)
      if (name?.kind !== 'name') fail(name, 'an exported function or class needs a name')
      exports.set(name?.text ?? '', local(name?.text ?? '', name))
      edits.push({ from: token.at, to: next.at, text: '' })
      continue
    }
    fail(token, 'this export form cannot be bundled')
  }

  let body = ''
  let last = 0
  for (const edit of edits.toSorted((a, b) => a.from - b.from)) {
    if (edit.from < last) continue // An import or export can include an already removed comment.
    body += source.slice(last, edit.from) + edit.text
    last = edit.to
  }
  body += source.slice(last)
  const mutable = new Map<string, number>()
  for (const [exported, name] of exports) {
    const keyword = variables.get(name)
    if (keyword !== undefined) mutable.set(exported, source.slice(0, keyword.at).split('\n').length)
  }
  return { file, body, imports, exports, mutable }
}

function field(value: unknown, wanted: string): unknown {
  return typeof value === 'object' && value !== null
    ? Object.entries(value).find(([name]) => name === wanted)?.[1]
    : undefined
}

function condition(entry: unknown): string | null | undefined {
  if (typeof entry === 'string' || entry === null) return entry
  if (typeof entry !== 'object') return undefined
  for (const name of ['browser', 'import', 'default']) {
    const found = condition(field(entry, name))
    if (found !== undefined) return found
  }
  return undefined
}

/** Whether every segment of `path` stays in the package: none is empty, `.`, `..` or `node_modules`, as in Node. */
function insidePackage(path: string): boolean {
  return path
    .split(/[/\\]/u)
    .every(
      (segment) => segment !== '' && segment !== '.' && segment !== '..' && segment.toLowerCase() !== 'node_modules',
    )
}

/** The file an `exports` entry names, when it is a `./` path inside the package; `null` blocks the subpath. */
function exportedFile(entry: unknown): string | undefined {
  const target = condition(entry)
  return target?.startsWith('./') === true && insidePackage(target.slice(2)) ? target : undefined
}

function exportTarget(manifest: unknown, subpath: string): string | undefined {
  const exportsField = field(manifest, 'exports')
  if (exportsField === undefined) {
    if (subpath !== '.') return subpath
    const main = field(manifest, 'module') ?? field(manifest, 'main')
    return typeof main === 'string' ? main : 'index.js'
  }
  const keys =
    typeof exportsField === 'object' && exportsField !== null && !Array.isArray(exportsField)
      ? Object.keys(exportsField)
      : []
  // Keys that start with `.` map subpaths; a string or a conditions object is what `.` exports. Node rejects a mix.
  if (!keys.some((key) => key.startsWith('.'))) return subpath === '.' ? exportedFile(exportsField) : undefined
  if (!keys.every((key) => key.startsWith('.'))) return undefined
  if (!subpath.includes('*') && keys.includes(subpath)) return exportedFile(field(exportsField, subpath))
  // Otherwise the `*` pattern with the longest text before its `*` matches, then the longest pattern.
  let best: string | undefined
  for (const key of keys) {
    const star = key.indexOf('*')
    if (star === -1 || star !== key.lastIndexOf('*')) continue
    if (subpath.length < key.length || !subpath.startsWith(key.slice(0, star))) continue
    if (!subpath.endsWith(key.slice(star + 1))) continue
    const bestStar = best?.indexOf('*') ?? -1
    if (best === undefined || star > bestStar || (star === bestStar && key.length > best.length)) best = key
  }
  if (best === undefined) return undefined
  const star = best.indexOf('*')
  const match = subpath.slice(star, subpath.length - (best.length - star - 1))
  if (!insidePackage(match)) return undefined
  return exportedFile(field(exportsField, best))?.replaceAll('*', () => match)
}

class Bundler {
  readonly root: string
  /** The package folder of every installed package the bundle includes. */
  readonly packages = new Set<string>()
  /** The real folder of every installed package whose `package.json` has `"sideEffects": false`. */
  private readonly pure = new Set<string>()
  /** Whether the package's model has a retrieve head; any other leaves out the code that only that head runs. */
  private readonly retrieves: boolean
  /** The chunks of installed gpu-engine copies that only a retrieve head runs (`vite.config.ts` names it). */
  private readonly retrieveChunks = new Set<string>()

  constructor(root: string, retrieves: boolean) {
    this.root = root
    this.retrieves = retrieves
  }

  private unresolved(from: string, message: string): never {
    throw engineError('BUILD_IMPORT_UNRESOLVED', `${where(this.root, from)}: ${message}`, {
      file: where(this.root, from),
    })
  }

  private unsupported(from: string, message: string): never {
    throw engineError('BUILD_SOURCE_UNSUPPORTED', `${where(this.root, from)}: ${message}`, {
      file: where(this.root, from),
    })
  }

  private resolvePackage(specifier: string, from: string): string {
    const parts = specifier.split('/')
    const name = specifier.startsWith('@') ? parts.slice(0, 2).join('/') : (parts[0] ?? '')
    const subpath = `.${specifier.slice(name.length)}`
    for (let dir = dirname(from); ; dir = dirname(dir)) {
      const packageDir = join(dir, 'node_modules', name)
      const manifestFile = join(packageDir, 'package.json')
      if (existsSync(manifestFile)) {
        const manifest: unknown = JSON.parse(readFileSync(manifestFile, 'utf8'))
        const target = exportTarget(manifest, subpath)
        if (target === undefined) this.unresolved(from, `${name} exports no \`${subpath}\` for import`)
        const file = resolve(packageDir, target)
        // A `*` pattern can match a folder, which Node does not import either.
        if (!existsSync(file) || !statSync(file).isFile()) {
          this.unresolved(from, `${specifier} resolves to ${target}, which is not a file`)
        }
        // pnpm links a workspace package into each folder that uses it: the real path bundles it once.
        const realDir = realpathSync(packageDir)
        this.packages.add(realDir)
        if (field(manifest, 'sideEffects') === false) this.pure.add(realDir)
        if (field(manifest, 'name') === 'gpu-engine') this.retrieveChunks.add(join(realDir, 'dist/retrieve.mjs'))
        return realpathSync(file)
      }
      if (dirname(dir) === dir) this.unresolved(from, `cannot find the package \`${name}\``)
    }
  }

  /** Whether the nearest `package.json` above `file` is an installed package's that has `"sideEffects": false`. */
  isPure(file: string): boolean {
    for (let dir = dirname(file); ; dir = dirname(dir)) {
      if (existsSync(join(dir, 'package.json'))) return this.pure.has(dir)
      if (dirname(dir) === dir) return false
    }
  }

  resolveImport(specifier: string, from: string): string {
    if (specifier.startsWith('node:') || builtinModules.includes(specifier)) {
      this.unsupported(from, `imports \`${specifier}\`, a Node built-in; the shipped module runs in browsers`)
    }
    if (specifier.startsWith('/') || specifier.startsWith('file:')) {
      this.unsupported(from, `imports the absolute path \`${specifier}\``)
    }
    if (specifier.startsWith('./') || specifier.startsWith('../')) {
      const file = resolve(dirname(from), specifier)
      if (!existsSync(file)) this.unresolved(from, `imports \`${specifier}\`, which does not exist`)
      return file
    }
    return this.resolvePackage(specifier, from)
  }

  readModule(file: string): ParsedModule {
    const parsed = this.parse(file)
    return !this.retrieves && this.retrieveChunks.has(file) ? leftOut(parsed) : parsed
  }

  private parse(file: string): ParsedModule {
    if (file.endsWith('.json'))
      this.unsupported(file, 'a JSON import cannot be bundled; export the data from a .ts file')
    const text = readFileSync(file, 'utf8')
    let source = text
    if (/\.[cm]?ts$/u.test(file)) {
      try {
        source = stripTypes(text)
      } catch (error) {
        this.unsupported(file, error instanceof Error ? (error.message.split('\n')[0] ?? '') : String(error))
      }
    }
    const path = relative(this.root, file)
    const own = !path.startsWith('..') && !path.split(sep).includes('node_modules')
    const parsed = parseModule(file, source, this.root, !own)
    // The bundle reads each module's exports once, so an export that a `let` or `var` holds would not follow a later
    // assignment, as an ES module import does. The package's own modules export constants; an installed package is
    // bundled as it is.
    const [mutable] = parsed.mutable
    if (own && mutable !== undefined) {
      const [name, line] = mutable
      throw engineError(
        'BUILD_SOURCE_UNSUPPORTED',
        `${where(this.root, file)}:${line}: exports \`${name}\` from a \`let\` or \`var\`; the bundle reads each export ` +
          'once, so a later assignment would not reach the importers. Export a `const`, or a function that returns the ' +
          'current value',
        { file: where(this.root, file), line },
      )
    }
    return parsed
  }
}

/**
 * Node's type stripping, without the experimental warning it prints on first use: the build's output is its own
 * lines, and the warning names a Node API the user never called.
 */
function stripTypes(text: string): string {
  const original: unknown = Reflect.get(process, 'emitWarning')
  const emit = process.emitWarning.bind(process)
  const quiet = (warning: string | Error, ...rest: unknown[]): void => {
    if (!String(warning).includes('stripTypeScriptTypes')) Reflect.apply(emit, process, [warning, ...rest])
  }
  Reflect.set(process, 'emitWarning', quiet)
  try {
    return stripTypeScriptTypes(text, { mode: 'strip' })
  } finally {
    Reflect.set(process, 'emitWarning', original)
  }
}

/** The retrieve chunk without its code: each export throws when called, and `loadModel` reports `RUN_HEAD_MISSING`. */
function leftOut(parsed: ParsedModule): ParsedModule {
  return {
    ...parsed,
    imports: [],
    exports: new Map([...parsed.exports.keys()].map((name) => [name, 'leftOut'])),
    body: "const leftOut = () => { throw new Error('RUN_HEAD_MISSING'); };",
  }
}

function moduleName(index: number): string {
  return `__gpuEngineModule${index}`
}

/** Wraps a module that runs once, on the first call. */
const LAZY = '__gpuEngineLazy'
const LAZY_HELPER = `const ${LAZY} = (run) => {
let exports;
return () => (exports ??= run());
};`

function propertyKey(name: string): string {
  return IDENTIFIER.test(name) ? name : JSON.stringify(name)
}

/** One `{ a, b: c }` text from `[outer, inner]` pairs. */
function pairs(entries: Iterable<readonly [string, string]>): string {
  return [...entries].map(([outer, inner]) => (outer === inner ? inner : `${propertyKey(outer)}: ${inner}`)).join(', ')
}

function access(source: string, name: string): string {
  return IDENTIFIER.test(name) ? `${source}.${name}` : `${source}[${JSON.stringify(name)}]`
}

export interface Bundle {
  readonly text: string
  /** The package folder of every installed package the bundle includes, for the licence header. */
  readonly packages: readonly string[]
}

/**
 * Bundles `entry` and everything it imports into the text of one ES module with no imports. Each module is wrapped in
 * a function, in import order, and its imports become reads of the modules wrapped before it. Comments name each
 * module relative to `root`, the package folder. A module only a dynamic `import()` reaches runs on its first call.
 * A module of a `"sideEffects": false` package is left out when nothing uses its exports, and so is gpu-engine's retrieve
 * code unless the package's model `retrieves`.
 * Throws `BUILD_SOURCE_UNSUPPORTED` or `BUILD_IMPORT_UNRESOLVED`.
 */
function assembleBundle(entry: string, root: string, retrieves: boolean): Bundle {
  const bundler = new Bundler(root, retrieves)
  const order: ParsedModule[] = []
  const targets = new Map<ParsedModule, string[]>()
  const done = new Map<string, number>()
  const open = new Set<string>()
  const dynamic: string[] = []
  const visit = (file: string): number => {
    const known = done.get(file)
    if (known !== undefined) return known
    if (open.has(file)) {
      throw engineError('BUILD_SOURCE_UNSUPPORTED', `${where(root, file)} is part of an import cycle`, {
        file: where(root, file),
      })
    }
    open.add(file)
    const parsed = bundler.readModule(file)
    const resolved = parsed.imports.map(({ specifier }) => bundler.resolveImport(specifier, file))
    targets.set(parsed, resolved)
    for (const [at, target] of resolved.entries()) {
      if (parsed.imports[at]?.dynamic === undefined) visit(target)
      else dynamic.push(target)
    }
    open.delete(file)
    order.push(parsed)
    done.set(file, order.length - 1)
    return order.length - 1
  }
  const entryIndex = visit(resolve(entry))
  const eager = order.length
  for (const target of dynamic) visit(target)
  const reference = (index: number): string => (index < eager ? moduleName(index) : `${moduleName(index)}()`)

  // Every module's exported names, `export *` included: the module's own names win, and `default` never passes through.
  const names = new Map<number, Map<string, string>>()
  const exportNames = (index: number): Map<string, string> => {
    const known = names.get(index)
    if (known !== undefined) return known
    const parsed = order[index]
    const all = new Map<string, string>()
    if (parsed === undefined) return all
    const resolved = targets.get(parsed) ?? []
    for (const [at, record] of parsed.imports.entries()) {
      if (!record.star) continue
      const source = done.get(resolved[at] ?? '') ?? -1
      for (const name of exportNames(source).keys()) {
        if (name !== 'default') all.set(name, access(reference(source), name))
      }
    }
    for (const [name, held] of parsed.exports) all.set(name, held)
    names.set(index, all)
    return all
  }

  // The modules the bundle keeps, each with the exports that are read. The entry keeps all of its exports, and a kept
  // module keeps every module it imports, except one of a `"sideEffects": false` package that nothing reads from.
  const used = new Map<number, Set<string>>()
  /** Whether a module has no code of its own, such as `gpu-engine`'s entry: it reads only what is read from it. */
  const passes = (parsed: ParsedModule): boolean => parsed.body.trim() === ''
  const targetOf = (parsed: ParsedModule, at: number): number => done.get(targets.get(parsed)?.[at] ?? '') ?? -1
  const keep = (index: number): Set<string> => {
    const known = used.get(index)
    if (known !== undefined) return known
    const read = new Set<string>()
    used.set(index, read)
    const parsed = order[index]
    if (parsed === undefined) return read
    for (const [at, record] of parsed.imports.entries()) {
      const target = targetOf(parsed, at)
      const file = order[target]?.file
      if (record.dynamic !== undefined) useAll(target)
      else if (file !== undefined && !bundler.isPure(file)) keep(target)
      if (!passes(parsed)) for (const item of record.bindings) useBinding(target, item)
    }
    return read
  }
  const use = (index: number, name: string): void => {
    const kept = keep(index)
    if (kept.has(name)) return
    kept.add(name)
    const parsed = order[index]
    if (parsed === undefined) return
    const held = parsed.exports.get(name)
    for (const [at, record] of parsed.imports.entries()) {
      const target = targetOf(parsed, at)
      if (record.star && held === undefined && exportNames(target).has(name)) use(target, name)
      for (const item of record.bindings) if (item.local === held) useBinding(target, item)
    }
  }
  // Apart from `use`, since a module can export a name that is itself `*`.
  const useAll = (index: number): void => {
    keep(index)
    for (const name of exportNames(index).keys()) use(index, name)
  }
  const useBinding = (index: number, { imported }: Binding): void =>
    imported === '*' ? useAll(index) : use(index, imported)
  useAll(entryIndex)

  const chunks = order.flatMap((parsed, index) => {
    const kept = used.get(index)
    if (kept === undefined) return []
    const exported = [...exportNames(index)].filter(([name]) => kept.has(name))
    const held = new Set(exported.map(([, local]) => local))
    const reads = parsed.imports.flatMap((record, at) => {
      const target = targetOf(parsed, at)
      const source = reference(target)
      if (record.dynamic !== undefined) return [`const ${record.dynamic} = () => ${source};`]
      const bindings = passes(parsed) ? record.bindings.filter((item) => held.has(item.local)) : record.bindings
      const whole = bindings.filter((item) => item.imported === '*')
      const named = bindings.filter((item) => item.imported !== '*')
      const lines = whole.map((item) => `const ${item.local} = ${source};`)
      if (named.length > 0) {
        lines.push(`const { ${pairs(named.map((item) => [item.imported, item.local] as const))} } = ${source};`)
      }
      // A module in the dynamic part runs when it is called, so an import that reads nothing still calls it.
      if (lines.length === 0 && target >= eager && used.has(target)) lines.push(`${source};`)
      return lines
    })
    return [
      `// ${where(root, parsed.file)}`,
      `const ${moduleName(index)} = ${index < eager ? '(' : `${LAZY}(`}() => {`,
      ...reads,
      parsed.body.trim(),
      `return { ${pairs(exported)} };`,
      index < eager ? '})();' : '});',
    ].join('\n')
  })
  const exported = [...exportNames(entryIndex).keys()]
  const named = exported.filter((item) => item !== 'default')
  const tail: string[] = []
  if (named.some((item) => !IDENTIFIER.test(item))) {
    throw engineError('BUILD_SOURCE_UNSUPPORTED', `${where(root, entry)} exports a name that is not an identifier`)
  }
  if (named.length > 0) tail.push(`export const { ${named.join(', ')} } = ${moduleName(entryIndex)};`)
  if (exported.includes('default')) tail.push(`export default ${moduleName(entryIndex)}.default;`)
  const lazy = [...used.keys()].some((index) => index >= eager) ? [LAZY_HELPER] : []
  const text = [...lazy, ...chunks, ...tail, ''].join('\n')
  return { text, packages: [...bundler.packages] }
}

function checkNoImports(text: string): void {
  const left = moduleImports(text)[0]
  if (left !== undefined) {
    throw engineError(
      'BUILD_SOURCE_UNSUPPORTED',
      `the bundle still loads \`${left.specifier}\` (a \`require\` call or an import the build cannot read)`,
    )
  }
}

/**
 * Bundles `entry` and everything it imports into the text of one ES module with no imports. Each module is wrapped in
 * a function, in import order, and its imports become reads of the modules wrapped before it. Comments name each
 * module relative to `root`, the package folder. A module only a dynamic `import()` reaches runs on its first call.
 * A module of a `"sideEffects": false` package is left out when nothing uses its exports.
 * Throws `BUILD_SOURCE_UNSUPPORTED` or `BUILD_IMPORT_UNRESOLVED`.
 */
export function bundle(entry: string, root: string): Bundle {
  const bundled = assembleBundle(entry, root, true)
  checkSyntaxSync(bundled.text)
  checkNoImports(bundled.text)
  return bundled
}

function syntaxError(text: string, detail: string): GpuEngineError {
  // Node prints `[stdin]:<line>`, that line, a `^` under the token it stopped at, and then the error.
  const lines = detail.split('\n')
  const at = lines.findIndex((entry) => /^\[stdin\]:\d+$/u.test(entry))
  const line = Number(lines[at]?.slice('[stdin]:'.length) ?? 0)
  const caret = lines[at + 2]?.indexOf('^') ?? -1
  const token = caret === -1 ? undefined : /^[\w$]+/u.exec(lines[at + 1]?.slice(caret) ?? '')?.[0]
  const before = text.split('\n').slice(0, line)
  const wrapper = before.findLastIndex((entry) =>
    /^const __gpuEngineModule\d+ = (?:__gpuEngineLazy)?\(\(\) => \{$/u.test(entry),
  )
  const file = before[wrapper - 1]?.replace(/^\/\/ /u, '') ?? 'the bundle'
  const problem = lines.find((entry) => /^\w*Error: /u.test(entry)) ?? 'it does not parse'
  const message =
    token === 'await'
      ? 'uses top-level `await`, which the bundle cannot keep: each module runs inside a function. Move the `await` ' +
        'into an async function, such as the `load` the package exports'
      : `does not parse once bundled (${problem})`
  return engineError('BUILD_SOURCE_UNSUPPORTED', `${file} ${message}`, { file })
}

/**
 * Parses the bundle as an ES module with Node, without running it. A module that is valid on its own can fail inside
 * the function the bundle wraps it in: a top-level `await` is the one case, since `await` is reserved in a module.
 * Either is `BUILD_SOURCE_UNSUPPORTED`, naming the module.
 */
function checkSyntaxSync(text: string): void {
  const result = spawnSync(process.execPath, ['--input-type=module', '--check'], { input: text, encoding: 'utf8' })
  if (result.status === 0) return
  throw syntaxError(text, result.stderr || String(result.error))
}

function checkSyntaxAsync(text: string): Promise<void> {
  return new Promise((resolvePromise, reject) => {
    const child = execFile(
      process.execPath,
      ['--input-type=module', '--check'],
      { encoding: 'utf8' },
      (error, _stdout, stderr) => {
        if (error === null) {
          resolvePromise()
          return
        }
        reject(syntaxError(text, stderr || error.message))
      },
    )
    // Ignore EPIPE if Node exits early on a syntax error before draining stdin.
    child.stdin?.on('error', () => {})
    child.stdin?.end(text)
  })
}

function readOptional(file: string): string | undefined {
  return existsSync(file) ? readFileSync(file, 'utf8') : undefined
}

const LICENCE_FILES = ['LICENSE', 'LICENSE.md', 'LICENSE.txt', 'LICENCE', 'LICENCE.md']

/** The copyright lines of `THIRD_PARTY_NOTICES.md`: one per `## project` section, from its Project and Licence lines. */
function noticeLines(text: string): string[] {
  const lines: string[] = []
  for (const section of text.split(/^## /mu).slice(1)) {
    const [title = ''] = section.split('\n')
    const project = /^- Project: (.+)$/mu.exec(section)?.[1]
    const licence = /^- Licen[cs]e: (.+)$/mu.exec(section)?.[1]
    if (licence !== undefined)
      lines.push(`- ${title.trim()}${project === undefined ? '' : ` (${project})`}: ${licence}`)
  }
  return lines
}

/**
 * The `/*! ... *\/` comment the bundle starts with: the licence of every bundled package and the copyright lines of
 * the third-party code each one adapts, so the notices ship with the code.
 */
export function licenceHeader(packages: readonly string[]): string {
  const lines = ['Built by `gpu-engine build`. Licences of the bundled packages:']
  for (const dir of packages.toSorted()) {
    const manifest: unknown = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'))
    const named = field(manifest, 'name')
    const name = typeof named === 'string' ? named : dir
    const licenceFile = LICENCE_FILES.map((file) => join(dir, file)).find((file) => existsSync(file))
    const licence = licenceFile === undefined ? undefined : readFileSync(licenceFile, 'utf8').trim()
    const declared = field(manifest, 'license')
    const fallback = typeof declared === 'string' ? declared : 'no licence file'
    lines.push('', `${name}: ${licence === undefined ? fallback : ''}`)
    if (licence !== undefined) lines.push(...licence.split('\n'))
    const notices = readOptional(join(dir, 'THIRD_PARTY_NOTICES.md'))
    const credits = notices === undefined ? [] : noticeLines(notices)
    if (credits.length > 0) {
      lines.push('', `Third-party code in ${name}, under the same MIT permission notice (THIRD_PARTY_NOTICES.md):`)
      lines.push(...credits)
    }
  }
  const body = lines.map((line) => (line === '' ? ' *' : ` * ${line.replaceAll('*/', '* /')}`.trimEnd()))
  return ['/*!', ...body, ' */', ''].join('\n')
}

function quote(text: string): string {
  return /['\\\n\r\u2028\u2029]/u.test(text) ? JSON.stringify(text) : `'${text}'`
}

const ROW_START = '{ id: '
const ROW_MIDDLE = ', text: '
const ROW_END = ' }'

/** One table row as `src/table.ts` holds it, the text the ship check looks for in the packed files. */
export function tableRowText(row: TableRow): string {
  return `${ROW_START}${quote(row.id)}${ROW_MIDDLE}${quote(row.text)}${ROW_END}`
}

/** Whether an odd number of backslashes comes before `at`, so the character there is escaped. False for -1. */
function isEscaped(text: string, at: number): boolean {
  let first = at
  while (text[first - 1] === '\\') first--
  return (at - first) % 2 === 1
}

/** Where the literal `quote` wrote at `start` ends, or -1 when none starts there or it does not end. */
function literalEnd(text: string, start: number): number {
  const mark = text[start]
  if (mark !== "'" && mark !== '"') return -1
  let last = text.indexOf(mark, start + 1)
  // `quote` escapes in double quotes only: a single-quoted literal holds no quote and no backslash.
  if (mark === '"') while (isEscaped(text, last)) last = text.indexOf(mark, last + 1)
  return last === -1 ? -1 : last + 1
}

/** Where the row `tableRowText` wrote at `start` ends, or -1 when the text there is not one. */
function rowEnd(text: string, start: number): number {
  const id = literalEnd(text, start + ROW_START.length)
  if (id === -1 || !text.startsWith(ROW_MIDDLE, id)) return -1
  const label = literalEnd(text, id + ROW_MIDDLE.length)
  return label === -1 || !text.startsWith(ROW_END, label) ? -1 : label + ROW_END.length
}

/**
 * The rows whose `tableRowText` is in none of `texts`, the same rows as a search of every text for every row, in one
 * pass over each text. A row's text says where it ends, so at most one can start at each `{ id: `. Every start is read,
 * also one inside another row's strings.
 */
export function missingTableRows(rows: readonly TableRow[], texts: readonly string[]): TableRow[] {
  const wanted = new Set(rows.map(tableRowText))
  const lengths = new Set([...wanted].map((text) => text.length))
  for (const text of texts) {
    let start = text.indexOf(ROW_START)
    while (start !== -1 && wanted.size > 0) {
      const end = rowEnd(text, start)
      if (lengths.has(end - start)) wanted.delete(text.slice(start, end))
      start = text.indexOf(ROW_START, start + 1)
    }
  }
  return wanted.size === 0 ? [] : rows.filter((row) => wanted.has(tableRowText(row)))
}

/** `src/table.ts`: the rows of the eval's table as a module the shipped entry imports. */
export function renderTable(file: string, rows: readonly TableRow[]): string {
  return [
    `// Written by \`gpu-engine build\` from ${file}, the table the eval names. Change that file, not this one.`,
    "import type { TableRow } from 'gpu-engine'",
    '',
    'export const table: readonly TableRow[] = [',
    ...rows.map((row) => `  ${tableRowText(row)},`),
    ']',
    '',
  ].join('\n')
}

/** The rows of a retrieve head's table, read from the path the eval names. Throws `DATA_*` when it cannot ship. */
export async function readShippedTable(project: Project): Promise<{ file: string; rows: TableRow[] } | undefined> {
  if (project.model.head.kind !== 'retrieve') return undefined
  const file = project.evaluation.table
  if (file === undefined) {
    throw engineError('DATA_SET_MISSING', 'a retrieve head needs eval.table, and the eval has none')
  }
  let bytes: Uint8Array
  try {
    bytes = await readDataBytes(project, file)
  } catch (error) {
    if (error instanceof GpuEngineError) throw error
    throw engineError('DATA_SET_MISSING', `${file} cannot be read, so the retrieve head has no table`, { file })
  }
  const { rows, invalid } = parseTable(new TextDecoder().decode(bytes))
  const [first] = invalid
  if (first !== undefined) {
    throw engineError('DATA_ROW_INVALID', `${file}: ${invalid.length} line(s) are not { id, text } rows`, {
      file,
      line: first,
    })
  }
  if (rows.length === 0) throw engineError('DATA_SET_MISSING', `${file} has 0 rows`, { file })
  return { file, rows }
}

export interface BuiltFile {
  readonly path: string
  readonly bytes: number
  readonly brotliBytes: number
}

async function writeIfChanged(file: string, text: string): Promise<void> {
  let current: string | undefined
  try {
    current = await readFile(file, 'utf8')
  } catch {
    current = undefined
  }
  if (current !== text) await writeFile(file, text)
}

/**
 * Builds the package in `project.dir`: `src/table.ts` for a retrieve head, then `dist/index.mjs` and
 * `dist/index.d.mts`, each written in full to a temporary file before either replaces its target.
 */
export async function build(project: Project): Promise<BuiltFile[]> {
  let tableEntry: { readonly path: string; readonly bytes: number; readonly brotli: Promise<number> } | undefined
  const table = await readShippedTable(project)
  if (table !== undefined) {
    const text = renderTable(table.file, table.rows)
    await writeIfChanged(join(project.dir, TABLE_MODULE_FILE), text)
    const brotli = brotliSizeAsync(Buffer.from(text))
    brotli.catch(() => {})
    tableEntry = { path: TABLE_MODULE_FILE, bytes: Buffer.byteLength(text), brotli }
  }
  const entry = join(project.dir, ENTRY_FILE)
  const bundled = assembleBundle(entry, project.dir, project.model.head.kind === 'retrieve')
  const moduleText = licenceHeader(bundled.packages) + bundled.text
  const syntaxCheck = checkSyntaxAsync(bundled.text)
  const moduleBrotli = brotliSizeAsync(Buffer.from(moduleText))
  syntaxCheck.catch(() => {})
  moduleBrotli.catch(() => {})

  let declarationText = ''
  let declarationError: unknown
  let hasDeclarationError = false
  try {
    declarationText = declarations(entry, project.dir)
  } catch (error) {
    declarationError = error
    hasDeclarationError = true
  }
  await syntaxCheck
  checkNoImports(bundled.text)
  if (hasDeclarationError) throw declarationError

  const declarationBrotli = brotliSizeAsync(Buffer.from(declarationText))
  declarationBrotli.catch(() => {})
  const files = [
    [BUILD_MODULE, moduleText],
    [BUILD_DECLARATIONS, declarationText],
  ] as const
  await mkdir(join(project.dir, 'dist'), { recursive: true })
  await replaceFiles(files.map(([path, text]) => [join(project.dir, path), text]))

  const written: BuiltFile[] = []
  const [tableBytes, moduleBytes, declarationBytes] = await Promise.all([
    tableEntry?.brotli,
    moduleBrotli,
    declarationBrotli,
  ])
  if (tableEntry !== undefined && tableBytes !== undefined) {
    written.push({ path: tableEntry.path, bytes: tableEntry.bytes, brotliBytes: tableBytes })
  }
  written.push(
    { path: BUILD_MODULE, bytes: Buffer.byteLength(moduleText), brotliBytes: moduleBytes },
    { path: BUILD_DECLARATIONS, bytes: Buffer.byteLength(declarationText), brotliBytes: declarationBytes },
  )
  return written
}

/** Follows symlinks before interpreting `..`, including in the parent path of a missing target. */
async function resolveTarget(target: string): Promise<string> {
  try {
    return await realpath(target)
  } catch (error) {
    if (errorCode(error) !== 'ENOENT') throw error
    if (target.endsWith('/') || target.endsWith(sep)) throw error
    let link: string
    try {
      link = await readlink(target)
    } catch (linkError) {
      if (errorCode(linkError) === 'ENOENT') return join(await realpath(dirname(target)), basename(target))
      throw linkError
    }
    return resolveTarget(isAbsolute(link) ? link : `${dirname(target)}${sep}${link}`)
  }
}

function errorCode(error: unknown): unknown {
  return typeof error === 'object' && error !== null && 'code' in error ? error.code : undefined
}

/**
 * Replaces each target with its text: every text goes to a temporary file beside its target first, and the renames
 * start once all are written, in order. A failure before the renames changes no target and removes the temporary
 * files; one between two renames leaves the earlier targets replaced (SPEC.md section 6, Build).
 */
async function replaceFiles(files: readonly (readonly [string, string])[]): Promise<void> {
  const resolved: { target: string; text: string; mode?: number }[] = []
  for (const [path, text] of files) {
    const target = await resolveTarget(path)
    let handle
    try {
      handle = await openFile(target, constants.O_WRONLY | constants.O_NONBLOCK)
    } catch (error) {
      if (errorCode(error) !== 'ENOENT') throw error
      resolved.push({ target, text })
      continue
    }
    try {
      const info = await handle.stat()
      if (!info.isFile()) throw new Error(`build output is not a regular file: ${target}`)
      resolved.push({ target, text, mode: info.mode & 0o777 })
    } finally {
      await handle.close()
    }
  }
  const staged: { readonly temp: string; readonly target: string }[] = []
  try {
    for (const { target, text, mode } of resolved) {
      const temp = join(dirname(target), `.${basename(target)}.${randomUUID()}.tmp`)
      try {
        await writeFile(temp, text, { flag: 'wx', mode: mode ?? 0o666 })
        if (mode !== undefined) await chmod(temp, mode)
      } catch (error) {
        // `wx` never opens a file that exists, so any other failure left at most a partial file of this build.
        if (errorCode(error) !== 'EEXIST') await rm(temp, { force: true })
        throw error
      }
      staged.push({ temp, target })
    }
    for (const { temp, target } of staged) await rename(temp, target)
  } finally {
    await Promise.all(staged.map(({ temp }) => rm(temp, { force: true })))
  }
}

/** `gpu-engine build`: prints each file it wrote with its bytes and Brotli bytes. */
export async function runBuild(ctx: CommandContext): Promise<number> {
  const project = await loadProject(ctx.dir)
  for (const file of await build(project)) {
    ctx.print(`wrote ${file.path} (${file.bytes} bytes, ${file.brotliBytes} Brotli bytes)`)
  }
  return 0
}
