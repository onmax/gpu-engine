// SPEC.md section 6, Build: `gpu-engine build` bundles src/index.ts into one module that imports nothing and declares
// its exports in dist/index.d.mts. The packages here install gpu-engine as its source (node_modules/gpu-engine links
// to src/), so the tests need no `pnpm build`.

import { createHash } from 'node:crypto'
import { cp, mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import ts from 'typescript'
import { afterAll, describe, expect, it } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { GpuEngineError } from '../../src/errors.ts'
import { build, bundle, parseModule } from '../../src/harness/build.ts'
import { declarations } from '../../src/harness/declarations.ts'
import { moduleImports } from '../../src/harness/module-imports.ts'
import { loadProject } from '../../src/harness/project.ts'
import { scaffold } from '../../src/harness/scaffold.ts'
import type { HeadKind } from '../../src/harness/scaffold.ts'
import { checkShip } from '../../src/harness/ship.ts'

const repo = join(import.meta.dirname, '../..')
const heads: readonly HeadKind[] = ['tag', 'pooled', 'retrieve']
const temps: string[] = []

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-build-'))
  temps.push(dir)
  return dir
}

async function write(dir: string, files: Readonly<Record<string, string>>): Promise<void> {
  for (const [path, text] of Object.entries(files)) {
    await mkdir(join(dir, path, '..'), { recursive: true })
    await writeFile(join(dir, path), text)
  }
}

/** Installs gpu-engine into `dir` as its source, and `@types/node` for the package's own typecheck. */
async function installEngine(dir: string): Promise<void> {
  const engine = join(dir, 'node_modules/gpu-engine')
  await mkdir(engine, { recursive: true })
  await symlink(join(repo, 'src'), join(engine, 'src'))
  for (const file of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) await cp(join(repo, file), join(engine, file))
  const manifest = {
    name: 'gpu-engine',
    type: 'module',
    exports: { '.': { types: './src/index.ts', import: './src/index.ts' } },
  }
  await writeFile(join(engine, 'package.json'), JSON.stringify(manifest))
  await mkdir(join(dir, 'node_modules/@types'), { recursive: true })
  await symlink(join(repo, 'node_modules/@types/node'), join(dir, 'node_modules/@types/node'))
}

/** The TypeScript errors of the project in `dir` (its tsconfig.json), as `file:line message`. */
function typeErrors(dir: string): string[] {
  const config = ts.readConfigFile(join(dir, 'tsconfig.json'), (file) => ts.sys.readFile(file))
  const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, dir)
  const program = ts.createProgram(parsed.fileNames, parsed.options)
  return ts.getPreEmitDiagnostics(program).map((diagnostic) => {
    const message = ts.flattenDiagnosticMessageText(diagnostic.messageText, ' ')
    const where = diagnostic.file === undefined ? '' : `${diagnostic.file.fileName}: `
    return `${where}TS${diagnostic.code} ${message}`
  })
}

/**
 * An app that installs the built package as `name` and uses it from `source`, checked with `strict` and
 * `skipLibCheck: false`. Returns its type errors.
 */
async function consumerErrors(pkg: string, name: string, source: string, lib: readonly string[]): Promise<string[]> {
  const app = await tempDir()
  const installed = join(app, 'node_modules', name)
  await mkdir(installed, { recursive: true })
  await cp(join(pkg, 'package.json'), join(installed, 'package.json'))
  await cp(join(pkg, 'dist'), join(installed, 'dist'), { recursive: true })
  const compilerOptions = {
    target: 'es2023',
    lib,
    module: 'nodenext',
    moduleResolution: 'nodenext',
    strict: true,
    exactOptionalPropertyTypes: true,
    noUncheckedIndexedAccess: true,
    skipLibCheck: false,
    noEmit: true,
    types: [],
  }
  await write(app, {
    'package.json': '{ "type": "module" }\n',
    'tsconfig.json': JSON.stringify({ compilerOptions, files: ['app.ts'] }),
    'app.ts': source,
  })
  return typeErrors(app)
}

const codeOf = (fn: () => unknown): string | undefined => {
  try {
    fn()
  } catch (error) {
    return error instanceof GpuEngineError ? error.diagnostic.code : undefined
  }
  return undefined
}

/** The `code: message` that `fn` throws. */
const failureOf = (fn: () => unknown): string | undefined => {
  try {
    fn()
  } catch (error) {
    return error instanceof GpuEngineError ? `${error.diagnostic.code}: ${error.diagnostic.message}` : String(error)
  }
  return undefined
}

describe('parseModule', () => {
  it('reads every static import and export form with the tokenizer, not by line', () => {
    const source = [
      "import a, { b as c, 'd e' as f } from './one.ts'",
      "import * as g from './two.ts'; import './three.ts'",
      'export const [x, y] = pair, { p: q, ...rest } = obj',
      'export let n = 1, m = 2',
      'export function run() {}',
      'export async function* stream() {}',
      'export class Box {}',
      "export { c as renamed, x as 'x y' }",
      "export { h } from './four.ts'",
      "export * from './five.ts'",
      "export * as ns from './six.ts'",
      'export default run',
      '// a comment that says import("nothing") and export { nothing }',
      "const text = `import { a } from 'b'\\n${'export const z = 1'}`",
      "const regex = /import('x')/u",
      "const string = 'export { y }'",
      '',
    ].join('\n')
    const parsed = parseModule('/pkg/src/index.ts', source, '/pkg')
    expect(parsed.imports.map((record) => record.specifier)).toEqual([
      './one.ts',
      './two.ts',
      './three.ts',
      './four.ts',
      './five.ts',
      './six.ts',
    ])
    expect(parsed.imports[0]?.bindings).toEqual([
      { imported: 'default', local: 'a' },
      { imported: 'b', local: 'c' },
      { imported: 'd e', local: 'f' },
    ])
    expect(parsed.imports[1]?.bindings).toEqual([{ imported: '*', local: 'g' }])
    expect(parsed.imports[4]?.star).toBe(true)
    expect([...parsed.exports.keys()]).toEqual([
      'x',
      'y',
      'q',
      'rest',
      'n',
      'm',
      'run',
      'stream',
      'Box',
      'renamed',
      'x y',
      'h',
      'ns',
      'default',
    ])
    expect(parsed.body).toContain('const [x, y] = pair, { p: q, ...rest } = obj')
    expect(parsed.body).toContain('import("nothing")')
    expect(parsed.body).toContain("`import { a } from 'b'")
    expect(parsed.body).not.toMatch(/^export\b/mu)
  })

  it('reads minified code, where a statement starts after `;` or `}`', () => {
    const parsed = parseModule('/m.mjs', 'import{a as b}from"./x.mjs";const c=b/2/1;function d(){}export{c as e,d};')
    expect(parsed.imports).toEqual([{ specifier: './x.mjs', bindings: [{ imported: 'a', local: 'b' }], star: false }])
    expect([...parsed.exports]).toEqual([
      ['e', 'c'],
      ['d', 'd'],
    ])
    expect(parsed.body).toBe('const c=b/2/1;function d(){}')
  })

  it('BUILD_SOURCE_UNSUPPORTED: a dynamic import(), or an import with attributes', () => {
    expect(codeOf(() => parseModule('/a.ts', "const m = await import('./x.ts')"))).toBe('BUILD_SOURCE_UNSUPPORTED')
    expect(codeOf(() => parseModule('/a.ts', "import data from './x.json' with { type: 'json' }"))).toBe(
      'BUILD_SOURCE_UNSUPPORTED',
    )
  })
})

describe('bundle', () => {
  it('bundles the entry, relative modules and an installed package into one module that imports nothing', async () => {
    const dir = await tempDir()
    await write(dir, {
      'node_modules/engine/package.json': JSON.stringify({
        name: 'engine',
        type: 'module',
        exports: { '.': { types: './x.d.ts', import: './dist/index.mjs' } },
      }),
      'node_modules/engine/dist/index.mjs': 'import{b as t}from"./chunk.mjs";export{t as twice};',
      'node_modules/engine/dist/chunk.mjs': 'const b=(x)=>x*2/1;export{b};',
      'src/weights.ts': "export const weightsHex: string = '0001'\n",
      'src/pair.ts': 'export const [first, second] = [3, 4]\nexport * from "./more.ts"\n',
      'src/more.ts': 'export const more = \'import { x } from "y"\'\n',
      'src/index.ts': [
        "import { twice } from 'engine'",
        "import type { Unused } from 'engine'",
        "import { weightsHex } from './weights.ts'",
        "import * as pair from './pair.ts'",
        "export { more } from './pair.ts'",
        '// import("a comment")',
        'export interface Shape { readonly n: number }',
        'export function run(n: number): number {',
        '  return twice(n) + weightsHex.length + pair.first + pair.second',
        '}',
        'export default run',
        'export const result = run(5)',
        '',
      ].join('\n'),
    })
    const { text, packages } = bundle(join(dir, 'src/index.ts'), dir)
    expect(moduleImports(text)).toEqual([])
    expect(packages).toEqual([join(dir, 'node_modules/engine')])
    await writeFile(join(dir, 'out.mjs'), text)
    const built: Readonly<Record<string, unknown>> = await import(pathToFileURL(join(dir, 'out.mjs')).href)
    expect(built.result).toBe(21)
    expect(built.more).toBe('import { x } from "y"')
    expect(built.default).toBe(built.run)
  })

  it('bundles a package that two links reach once, by its real path', async () => {
    const dir = await tempDir()
    await write(dir, {
      'store/engine/package.json': JSON.stringify({ name: 'engine', type: 'module', exports: './index.mjs' }),
      'store/engine/index.mjs': 'export const token = {};',
      'other/src/pick.ts': "import { token } from 'engine'\nexport const picked = token\n",
      'app/index.ts': [
        "import { token } from 'engine'",
        "import { picked } from '../other/src/pick.ts'",
        'export const same = token === picked',
        '',
      ].join('\n'),
    })
    for (const folder of ['other', 'app']) {
      await mkdir(join(dir, folder, 'node_modules'), { recursive: true })
      await symlink(join(dir, 'store/engine'), join(dir, folder, 'node_modules/engine'))
    }
    const { text, packages } = bundle(join(dir, 'app/index.ts'), dir)
    expect(packages).toEqual([await realpath(join(dir, 'store/engine'))])
    expect(text.match(/= \{\};/gu)).toHaveLength(1)
    await writeFile(join(dir, 'out.mjs'), text)
    const built: Readonly<Record<string, unknown>> = await import(pathToFileURL(join(dir, 'out.mjs')).href)
    expect(built.same).toBe(true)
  })

  it('BUILD_SOURCE_UNSUPPORTED for a Node built-in, BUILD_IMPORT_UNRESOLVED for a missing file or package', async () => {
    const dir = await tempDir()
    await write(dir, {
      'a.ts': "import { readFileSync } from 'node:fs'\nexport const read = readFileSync\n",
      'b.ts': "import { x } from './missing.ts'\nexport const y = x\n",
      'c.ts': "import { x } from 'not-installed'\nexport const y = x\n",
    })
    expect(codeOf(() => bundle(join(dir, 'a.ts'), dir))).toBe('BUILD_SOURCE_UNSUPPORTED')
    expect(codeOf(() => bundle(join(dir, 'b.ts'), dir))).toBe('BUILD_IMPORT_UNRESOLVED')
    expect(codeOf(() => bundle(join(dir, 'c.ts'), dir))).toBe('BUILD_IMPORT_UNRESOLVED')
  })

  it('BUILD_SOURCE_UNSUPPORTED for an export a `let` holds, which the bundle would copy once, in its own modules', async () => {
    const dir = await tempDir()
    const counter = 'let count = 0\nexport { count }\nexport function increment(): void {\n  count++\n}\n'
    await write(dir, {
      'src/counter.ts': counter,
      'src/index.ts':
        "import { count, increment } from './counter.ts'\nexport const read = () => (increment(), count)\n",
      'node_modules/counter/package.json': JSON.stringify({ name: 'counter', type: 'module', exports: './index.mjs' }),
      'node_modules/counter/index.mjs': counter.replace(': void', ''),
      'installed.ts': "import { count } from 'counter'\nexport const start = count\n",
    })
    expect(failureOf(() => bundle(join(dir, 'src/index.ts'), dir))).toBe(
      'BUILD_SOURCE_UNSUPPORTED: src/counter.ts:1: exports `count` from a `let` or `var`; the bundle reads each ' +
        'export once, so a later assignment would not reach the importers. Export a `const`, or a function that ' +
        'returns the current value',
    )
    // An installed package is bundled as it is: minified code exports `var` bindings it never reassigns.
    expect(codeOf(() => bundle(join(dir, 'installed.ts'), dir))).toBeUndefined()
  })

  it('BUILD_SOURCE_UNSUPPORTED for an exported `var` declared inside a top-level block, which is module scope', async () => {
    const dir = await tempDir()
    await write(dir, { 'src/index.ts': '{\n  var count = 0\n}\nexport { count }\nexport const bump = () => count++\n' })
    expect(failureOf(() => bundle(join(dir, 'src/index.ts'), dir))).toMatch(
      /^BUILD_SOURCE_UNSUPPORTED: src\/index\.ts:2: exports `count` from a `let` or `var`/u,
    )
  })

  it('bundles a string or a property named `let` or `var`, which declares nothing', async () => {
    const dir = await tempDir()
    await write(dir, {
      'src/index.ts': "export const word = 'let'\nexport const keys = { var: 1, let: 2 }\nexport const other = 'var'\n",
    })
    expect(codeOf(() => bundle(join(dir, 'src/index.ts'), dir))).toBeUndefined()
  })

  it('BUILD_SOURCE_UNSUPPORTED for a top-level await, which Node rejects inside the function a module runs in', async () => {
    const dir = await tempDir()
    await write(dir, {
      'src/ready.ts': 'export const ready = await Promise.resolve(1)\n',
      'src/index.ts': [
        "import { ready } from './ready.ts'",
        'export const later = async (value: Promise<number>) => (await value) + ready',
        '',
      ].join('\n'),
      'src/fine.ts':
        'export const run = async (value: Promise<number>) => {\n  for await (const x of [value]) return x\n}\n',
    })
    expect(failureOf(() => bundle(join(dir, 'src/index.ts'), dir))).toBe(
      'BUILD_SOURCE_UNSUPPORTED: src/ready.ts uses top-level `await`, which the bundle cannot keep: each module runs ' +
        'inside a function. Move the `await` into an async function, such as the `load` the package exports',
    )
    expect(codeOf(() => bundle(join(dir, 'src/fine.ts'), dir))).toBeUndefined()
  })
})

describe('declarations', { timeout: 60_000 }, () => {
  it('declares what a conditional type, a mapped type and a default expression name, so a strict app typechecks', async () => {
    const pkg = await tempDir()
    await write(pkg, {
      'package.json': JSON.stringify({ name: 'shapes', type: 'module', exports: { types: './dist/index.d.mts' } }),
      'src/index.ts': [
        'interface Hidden { readonly size: number }',
        'interface Yes { readonly yes: true }',
        'interface No { readonly no: true }',
        'export type Check<T> = T extends Hidden ? Yes : No',
        'export type Sizes<T> = { readonly [K in keyof T]: Hidden }',
        'const make = (): { readonly hidden: Hidden } => ({ hidden: { size: 1 } })',
        'export default make()',
        '',
      ].join('\n'),
    })
    await write(pkg, { 'dist/index.d.mts': declarations(join(pkg, 'src/index.ts'), pkg) })
    const app = [
      "import shapes from 'shapes'",
      "import type { Check, Sizes } from 'shapes'",
      'export const size: number = shapes.hidden.size',
      'export const yes: Check<{ size: 2 }> = { yes: true }',
      'export const no: Check<string> = { no: true }',
      'export const sizes: Sizes<{ a: 1 }> = { a: { size: 3 } }',
      '',
    ].join('\n')
    expect(await consumerErrors(pkg, 'shapes', app, ['es2023'])).toEqual([])
  })

  it('declares an anonymous default export beside a named `_default` export', async () => {
    const pkg = await tempDir()
    await write(pkg, {
      'package.json': JSON.stringify({ name: 'both', type: 'module', exports: { types: './dist/index.d.mts' } }),
      'src/index.ts': "export const _default = 'named'\nexport default { size: 1 }\n",
    })
    await write(pkg, { 'dist/index.d.mts': declarations(join(pkg, 'src/index.ts'), pkg) })
    const app = [
      "import both, { _default } from 'both'",
      'export const size: number = both.size',
      "export const named: 'named' = _default",
      '',
    ].join('\n')
    expect(await consumerErrors(pkg, 'both', app, ['es2023'])).toEqual([])
  })

  it('BUILD_SOURCE_UNSUPPORTED for an anonymous default export re-exported under another name', async () => {
    const pkg = await tempDir()
    await write(pkg, {
      'package.json': '{ "type": "module" }\n',
      'src/model.ts': 'export default { size: 1 }\n',
      'src/index.ts': "export { default as prediction } from './model.ts'\n",
      'src/imported.ts': "import model from './model.ts'\nexport { model as prediction }\n",
    })
    const message =
      'BUILD_SOURCE_UNSUPPORTED: src/index.ts exports `prediction`, an anonymous default export under another name, ' +
      'which the declarations cannot name; give the default a name where it is declared'
    expect(failureOf(() => declarations(join(pkg, 'src/index.ts'), pkg))).toBe(message)
    expect(failureOf(() => declarations(join(pkg, 'src/imported.ts'), pkg))).toBe(message.replace('index', 'imported'))
  })

  it('BUILD_SOURCE_UNSUPPORTED when the written file would not typecheck, such as a key that is a local symbol', async () => {
    const pkg = await tempDir()
    await write(pkg, {
      'package.json': '{ "type": "module" }\n',
      'src/index.ts': "const key: unique symbol = Symbol('key')\nexport const box = { [key]: 1 }\n",
    })
    expect(failureOf(() => declarations(join(pkg, 'src/index.ts'), pkg))).toBe(
      'BUILD_SOURCE_UNSUPPORTED: src/index.ts exports a type that dist/index.d.mts cannot declare, so the file would ' +
        "not typecheck (1 error(s); the first: dist/index.d.mts:4: TS2304 Cannot find name 'key'.)",
    )
  })
})

describe('gpu-engine build', () => {
  it.each(heads)(
    'a fresh %s package typechecks, builds, and its declarations typecheck in strict DOM and Node-only apps',
    async (head) => {
      const dir = join(await tempDir(), 'demo')
      await scaffold(dir, 'demo', head)
      await installEngine(dir)
      expect(typeErrors(dir)).toEqual([])

      const out: string[] = []
      const code = await main(['build'], {
        cwd: dir,
        print: (line) => out.push(line),
        printError: (line) => out.push(line),
      })
      expect(out.join('\n')).toMatch(/^wrote dist\/index\.mjs \(\d+ bytes, \d+ Brotli bytes\)$/mu)
      expect(code).toBe(0)
      const text = await readFile(join(dir, 'dist/index.mjs'), 'utf8')
      expect(moduleImports(text)).toEqual([])
      // The MIT notices of the runtime and of the code it adapts ship inside the module.
      expect(text).toMatch(/^\/\*!\n/u)
      expect(text).toContain('Permission is hereby granted, free of charge')
      expect(text).toContain('Copyright (c) 2026 Anand Chowdhary')
      expect(text).toContain('Copyright (c) 2025-PRESENT Anthony Fu')

      // Nothing is promoted, so the load fails, and says so from run() instead of throwing.
      const built: { load(options: { backend: 'cpu' }): Promise<{ run(text: string): Promise<readonly unknown[]> }> } =
        await import(pathToFileURL(join(dir, 'dist/index.mjs')).href)
      const [error] = await (await built.load({ backend: 'cpu' })).run('two cups of flour')
      expect(error).toMatchObject({ code: 'WEIGHTS_FORMAT_INVALID' })

      const app = [
        "import { load } from 'demo'",
        "import type { LoadOptions, Loaded, Result } from 'demo'",
        "const options: LoadOptions = { backend: 'cpu' }",
        'const model: Loaded = await load(options)',
        "const [error, result] = await model.run('text')",
        'export const out: Result | string = error === undefined ? result : error.code',
        'export const backend: string = model.inspect().backend',
        'await model.destroy()',
        '',
      ].join('\n')
      expect(await consumerErrors(dir, 'demo', app, ['es2023', 'dom'])).toEqual([])
      // A Node-only app: no DOM types, so the declarations may name no DOM global.
      expect(await consumerErrors(dir, 'demo', app, ['es2023'])).toEqual([])
    },
    60_000,
  )

  it('ships the table the eval names, and the ship check holds the build to it and to the report', async () => {
    const dir = await tempDir()
    await cp(join(repo, 'examples/retrieve'), dir, {
      recursive: true,
      filter: (source) => !/[/\\](node_modules|dist)$/u.test(source),
    })
    await installEngine(dir)
    await write(dir, {
      'tsconfig.json': (await readFile(join(dir, 'tsconfig.json'), 'utf8')).replace(
        '../../src/index.ts',
        join(repo, 'src/index.ts'),
      ),
    })
    const original = await readFile(join(dir, 'data/table.jsonl'), 'utf8')
    // The configured table is another file than data/table.jsonl, with one row renamed.
    const configured = original.replace('"text":"new document"', '"text":"new blank document"')
    expect(configured).not.toBe(original)
    await write(dir, { 'tables/commands.jsonl': configured })
    const evalFile = join(dir, 'command-lookup.eval.ts')
    const source = await readFile(evalFile, 'utf8')
    expect(source).toContain("table: 'data/table.jsonl',")
    // The runtime bundles from source here, not minified, so the size budget gets room.
    const edited = source
      .replace("table: 'data/table.jsonl',", "table: 'tables/commands.jsonl',")
      .replace('ship: { brotliBytes: 40_000,', 'ship: { brotliBytes: 80_000,')
    expect(edited).toContain('brotliBytes: 80_000')
    await writeFile(evalFile, edited)

    const project = await loadProject(dir)
    await build(project)
    const table = await readFile(join(dir, 'src/table.ts'), 'utf8')
    expect(table).toContain("{ id: 'new-document', text: 'new blank document' },")
    const built: {
      load(options: { backend: 'cpu' }): Promise<{ run(text: string): Promise<readonly [unknown, unknown]> }>
    } = await import(pathToFileURL(join(dir, 'dist/index.mjs')).href)
    const [error, id] = await (await built.load({ backend: 'cpu' })).run('open a new blank document')
    expect(error).toBeUndefined()
    expect(configured).toContain(`{"id":"${String(id)}",`)
    expect(await checkShip(project)).toEqual([])

    // A report that recorded the table pins it: a table edited after the promotion is a stale build.
    const report: { data: Record<string, unknown> } = JSON.parse(await readFile(join(dir, 'report.json'), 'utf8'))
    const sha256 = createHash('sha256').update(configured).digest('hex')
    report.data.table = { 'tables/commands.jsonl': { sha256, examples: configured.trim().split('\n').length } }
    await writeFile(join(dir, 'report.json'), `${JSON.stringify(report, null, 2)}\n`)
    expect(await checkShip(project)).toEqual([])
    await writeFile(join(dir, 'tables/commands.jsonl'), configured.replace('new blank document', 'new empty document'))
    const found = await checkShip(project)
    expect(found.map(({ code, message }) => [code, message])).toEqual([
      ['SHIP_BUILD_STALE', 'tables/commands.jsonl no longer has the SHA-256 that report.json records for the table'],
      [
        'SHIP_BUILD_STALE',
        'no packed file holds 1 row of tables/commands.jsonl, so the build ships another table than the one evaluated',
      ],
    ])
  }, 60_000)

  it('BUILD_TYPES_FAILED: a type error in the package stops the build before dist/ is written', async () => {
    const dir = join(await tempDir(), 'demo')
    await scaffold(dir, 'demo', 'pooled')
    await installEngine(dir)
    await writeFile(join(dir, 'src/weights.ts'), 'export const weightsHex: number = 1\n')
    const errors: string[] = []
    const code = await main(['build'], { cwd: dir, print: () => {}, printError: (line) => errors.push(line) })
    expect(code).toBe(1)
    expect(errors.join('\n')).toMatch(
      /^BUILD_TYPES_FAILED: 1 type error\(s\) in the package; the first: src\/index\.ts:/u,
    )
    await expect(readFile(join(dir, 'dist/index.mjs'))).rejects.toThrow()
  }, 60_000)
})
