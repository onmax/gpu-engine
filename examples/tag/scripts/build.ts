// Builds the shipped module, dist/index.mjs: src/index.ts with everything it imports, the gpu-engine runtime and the
// promoted weights included, as one ES module that imports nothing. Run it with `npm run build` after a promotion.
//
// It is a small bundler with no dependencies. Each module is wrapped in a function, in import order, and its imports
// become reads of the modules wrapped before it, so names never collide. It reads static `import` and `export`
// statements only: `import a, { b as c } from`, `import * as d from`, `export { e as f }`, `export { g } from`, and
// `export` before `const`, `let`, `var`, `function`, `class` or `default`. Anything else stops the build and names the
// file, and so does a `node:` import: the shipped module runs in browsers.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { builtinModules, stripTypeScriptTypes } from 'node:module'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

interface Binding {
  readonly imported: string
  readonly local: string
}

interface ImportRecord {
  readonly specifier: string
  readonly bindings: readonly Binding[]
  readonly namespace?: string
}

interface ParsedModule {
  readonly file: string
  readonly body: string
  readonly imports: readonly ImportRecord[]
  /** Exported name to the local name that holds it. */
  readonly exports: ReadonlyMap<string, string>
}

const IDENTIFIER = /^[\p{L}_$][\p{L}\p{N}_$]*$/u
const IMPORT = /^[ \t]*import\s+([^'"`;]*?)\s*from\s*(['"])([^'"\n]+)\2[ \t]*;?/gmu
const SIDE_EFFECT_IMPORT = /^[ \t]*import\s*(['"])([^'"\n]+)\1[ \t]*;?/gmu
const REEXPORT = /^[ \t]*export\s*\{([^}]*)\}\s*from\s*(['"])([^'"\n]+)\2[ \t]*;?/gmu
const EXPORT_LIST = /^[ \t]*export\s*\{([^}]*)\}[ \t]*;?/gmu
const EXPORT_DECLARATION =
  /^([ \t]*)export\s+(default\s+)?((?:async\s+)?function\s*\*?\s*|class\s+|const\s+|let\s+|var\s+)([\p{L}_$][\p{L}\p{N}_$]*)/gmu
const EXPORT_DEFAULT = /^([ \t]*)export\s+default\s+/gmu
const LEFTOVER = /^[ \t]*(?:import\s*[\p{L}_${*'"]|export\b)/mu
const DEFAULT_LOCAL = '__gpuEngineDefault'

class BuildError extends Error {}

function fail(file: string, message: string): never {
  throw new BuildError(`${relative(process.cwd(), file)}: ${message}`)
}

function binding(text: string, file: string): Binding {
  const [imported = '', local = imported] = text.split(/\s+as\s+/u).map((part) => part.trim())
  if (!IDENTIFIER.test(local) || !(IDENTIFIER.test(imported) || imported === 'default')) {
    fail(file, `cannot bundle the import or export name \`${text}\``)
  }
  return { imported, local }
}

function bindings(list: string, file: string): Binding[] {
  return list
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part !== '')
    .map((part) => binding(part, file))
}

function importClause(clause: string, specifier: string, file: string): ImportRecord {
  let rest = clause
  const found: Binding[] = []
  let namespace: string | undefined
  const named = /\{([^}]*)\}/u.exec(rest)
  if (named !== null) {
    found.push(...bindings(named[1] ?? '', file))
    rest = rest.replace(named[0], '')
  }
  const star = /\*\s*as\s+([\p{L}_$][\p{L}\p{N}_$]*)/u.exec(rest)
  if (star !== null) {
    namespace = star[1]
    rest = rest.replace(star[0], '')
  }
  for (const part of rest.split(',')) {
    const name = part.trim()
    if (name === '') continue
    if (!IDENTIFIER.test(name)) fail(file, `cannot bundle the import \`${clause}\``)
    found.push({ imported: 'default', local: name })
  }
  return namespace === undefined ? { specifier, bindings: found } : { specifier, bindings: found, namespace }
}

/** Splits one module into its body without import and export syntax, its imports and its exports. */
export function parseModule(file: string, source: string): ParsedModule {
  const imports: ImportRecord[] = []
  const exports = new Map<string, string>()
  let reexports = 0
  let body = source
    .replace(IMPORT, (_, clause: string, _quote: string, specifier: string) => {
      imports.push(importClause(clause, specifier, file))
      return ''
    })
    .replace(SIDE_EFFECT_IMPORT, (_, _quote: string, specifier: string) => {
      imports.push({ specifier, bindings: [] })
      return ''
    })
    .replace(REEXPORT, (_, list: string, _quote: string, specifier: string) => {
      const renamed = bindings(list, file).map(({ imported, local }) => {
        const held = `__gpuEngineReexport${reexports++}`
        exports.set(local, held)
        return { imported, local: held }
      })
      imports.push({ specifier, bindings: renamed })
      return ''
    })
    .replace(EXPORT_LIST, (_, list: string) => {
      for (const { imported, local } of bindings(list, file)) exports.set(local, imported)
      return ''
    })
    .replace(EXPORT_DECLARATION, (_, indent: string, isDefault: string | undefined, keyword: string, name: string) => {
      if (isDefault !== undefined && !/function|class/u.test(keyword)) {
        fail(file, `cannot bundle \`export default ${keyword.trim()}\``)
      }
      exports.set(isDefault === undefined ? name : 'default', name)
      return `${indent}${keyword}${name}`
    })
    .replace(EXPORT_DEFAULT, (_, indent: string) => {
      exports.set('default', DEFAULT_LOCAL)
      return `${indent}const ${DEFAULT_LOCAL} = `
    })
  const leftover = LEFTOVER.exec(body)
  if (leftover !== null) {
    const line = body.slice(0, leftover.index).split('\n').length
    fail(file, `line ${line}: this import or export form cannot be bundled`)
  }
  if (/\bimport\s*\(/u.test(body)) fail(file, 'a dynamic `import()` cannot be bundled')
  body = body.replace(/^#!.*$/mu, '')
  return { file, body, imports, exports }
}

/** The entry file of an installed package for `import`, found from `from` up through `node_modules`. */
function resolvePackage(specifier: string, from: string): string {
  const parts = specifier.split('/')
  const name = specifier.startsWith('@') ? parts.slice(0, 2).join('/') : (parts[0] ?? '')
  const subpath = `.${specifier.slice(name.length)}`
  for (let dir = dirname(from); ; dir = dirname(dir)) {
    const root = join(dir, 'node_modules', name)
    const manifestFile = join(root, 'package.json')
    if (existsSync(manifestFile)) {
      const manifest: unknown = JSON.parse(readFileSync(manifestFile, 'utf8'))
      const target = exportTarget(manifest, subpath)
      if (target === undefined) fail(from, `${name} exports no \`${subpath}\` for import`)
      return resolve(root, target)
    }
    if (dirname(dir) === dir) fail(from, `cannot find the package \`${name}\`; run \`npm install\``)
  }
}

function field(value: unknown, wanted: string): unknown {
  return typeof value === 'object' && value !== null
    ? Object.entries(value).find(([name]) => name === wanted)?.[1]
    : undefined
}

function exportTarget(manifest: unknown, subpath: string): string | undefined {
  const exportsField = field(manifest, 'exports')
  if (exportsField === undefined) {
    if (subpath !== '.') return undefined
    const main = field(manifest, 'module') ?? field(manifest, 'main')
    return typeof main === 'string' ? main : 'index.js'
  }
  const entry = typeof exportsField === 'string' && subpath === '.' ? exportsField : field(exportsField, subpath)
  return condition(entry)
}

function condition(entry: unknown): string | undefined {
  if (typeof entry === 'string') return entry
  if (typeof entry !== 'object' || entry === null) return undefined
  for (const name of ['browser', 'import', 'default']) {
    const found = condition(field(entry, name))
    if (found !== undefined) return found
  }
  return undefined
}

function resolveImport(specifier: string, from: string): string {
  if (specifier.startsWith('node:') || builtinModules.includes(specifier)) {
    fail(from, `imports \`${specifier}\`, a Node built-in; the shipped module runs in browsers`)
  }
  if (specifier.startsWith('./') || specifier.startsWith('../')) return resolve(dirname(from), specifier)
  if (specifier.startsWith('/') || specifier.startsWith('file:'))
    fail(from, `imports the absolute path \`${specifier}\``)
  return resolvePackage(specifier, from)
}

function readModule(file: string): ParsedModule {
  const text = readFileSync(file, 'utf8')
  if (file.endsWith('.json')) fail(file, 'a JSON import cannot be bundled; export the data from a .ts file')
  const source = /\.[cm]?ts$/u.test(file) ? stripTypeScriptTypes(text, { mode: 'strip' }) : text
  return parseModule(file, source)
}

function moduleName(index: number): string {
  return `__gpuEngineModule${index}`
}

function propertyKey(name: string): string {
  return IDENTIFIER.test(name) ? name : JSON.stringify(name)
}

function pairs(entries: Iterable<readonly [string, string]>): string {
  return [...entries].map(([outer, inner]) => (outer === inner ? inner : `${propertyKey(outer)}: ${inner}`)).join(', ')
}

/**
 * Bundles `entry` and everything it imports into the text of one ES module with no imports. Comments name each module
 * relative to `root`, the package folder.
 */
export function bundle(entry: string, root: string): string {
  const order: ParsedModule[] = []
  const resolved = new Map<ParsedModule, string[]>()
  const done = new Map<string, number>()
  const open = new Set<string>()
  const visit = (file: string): number => {
    const known = done.get(file)
    if (known !== undefined) return known
    if (open.has(file)) fail(file, 'is part of an import cycle, which cannot be bundled')
    open.add(file)
    const parsed = readModule(file)
    resolved.set(
      parsed,
      parsed.imports.map(({ specifier }) => resolveImport(specifier, file)),
    )
    for (const target of resolved.get(parsed) ?? []) visit(target)
    open.delete(file)
    order.push(parsed)
    done.set(file, order.length - 1)
    return order.length - 1
  }
  const entryIndex = visit(resolve(entry))
  const chunks = order.map((parsed, index) => {
    const targets = resolved.get(parsed) ?? []
    const reads = parsed.imports.flatMap((record, at) => {
      const source = moduleName(done.get(targets[at] ?? '') ?? -1)
      const lines: string[] = []
      if (record.namespace !== undefined) lines.push(`const ${record.namespace} = ${source};`)
      if (record.bindings.length > 0) {
        lines.push(
          `const { ${pairs(record.bindings.map((item) => [item.imported, item.local] as const))} } = ${source};`,
        )
      }
      return lines
    })
    return [
      `// ${relative(root, parsed.file)}`,
      `const ${moduleName(index)} = (() => {`,
      ...reads,
      parsed.body.trim(),
      `return { ${pairs(parsed.exports)} };`,
      '})();',
    ].join('\n')
  })
  const exported = [...(order[entryIndex]?.exports.keys() ?? [])]
  const named = exported.filter((item) => item !== 'default')
  const tail: string[] = []
  if (named.length > 0) tail.push(`export const { ${named.map(propertyKey).join(', ')} } = ${moduleName(entryIndex)};`)
  if (exported.includes('default')) tail.push(`export default ${moduleName(entryIndex)}.default;`)
  return [
    '// Built by scripts/build.ts from src/index.ts: the gpu-engine runtime and the promoted weights, no imports.',
    ...chunks,
    ...tail,
    '',
  ].join('\n')
}

function quote(text: string): string {
  return /['\\\n]/u.test(text) ? JSON.stringify(text) : `'${text}'`
}

/** `src/table.ts`: the rows of `data/table.jsonl` (a retrieve head's table) as a module the entry can import. */
export function renderTable(jsonl: string): string {
  const rows = jsonl
    .split('\n')
    .filter((line) => line.trim() !== '')
    .map((line, index) => {
      const row: unknown = JSON.parse(line)
      const id = field(row, 'id')
      const text = field(row, 'text')
      if (typeof id !== 'string' || typeof text !== 'string') {
        throw new BuildError(`data/table.jsonl: line ${index + 1} is not a { "id": string, "text": string } row`)
      }
      return `{ id: ${quote(id)}, text: ${quote(text)} }`
    })
  return [
    '// Generated by scripts/build.ts from data/table.jsonl. Do not edit: change data/table.jsonl and run the build.',
    "import type { TableRow } from 'gpu-engine'",
    '',
    'export const table: readonly TableRow[] = [',
    ...rows.map((row) => `  ${row},`),
    ']',
    '',
  ].join('\n')
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const root = resolve(import.meta.dirname, '..')
  try {
    const tableFile = join(root, 'data/table.jsonl')
    if (existsSync(tableFile)) writeFileSync(join(root, 'src/table.ts'), renderTable(readFileSync(tableFile, 'utf8')))
    const text = bundle(join(root, 'src/index.ts'), root)
    mkdirSync(join(root, 'dist'), { recursive: true })
    writeFileSync(join(root, 'dist/index.mjs'), text)
    process.stdout.write(`wrote dist/index.mjs (${Buffer.byteLength(text)} bytes)\n`)
  } catch (error) {
    if (!(error instanceof BuildError)) throw error
    process.stderr.write(`build failed: ${error.message}\n`)
    process.exitCode = 1
  }
}
