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
  const dir = await realpath(await mkdtemp(join(tmpdir(), 'gpu-engine-build-')))
  temps.push(dir)
  return dir
}

async function write(dir: string, files: Readonly<Record<string, string>>): Promise<void> {
  for (const [path, text] of Object.entries(files)) {
    await mkdir(join(dir, path, '..'), { recursive: true })
    await writeFile(join(dir, path), text)
  }
}

/** The files of the package `name` installed under node_modules, with `exports` in its manifest. */
function packageFiles(name: string, exports: unknown, files: Readonly<Record<string, string>>): Record<string, string> {
  return {
    [`node_modules/${name}/package.json`]: JSON.stringify({ name, type: 'module', exports }),
    ...Object.fromEntries(Object.entries(files).map(([path, text]) => [`node_modules/${name}/${path}`, text])),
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
    expect(parsed.body).not.toContain('import("nothing")')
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

  it('omits model line comments while keeping notices, directives and dependency comments', () => {
    const source = '// explanation\n//! keep\nconst s = "// literal"'
    const notice = '// Copyright 2026\n// All rights reserved\n'
    expect(parseModule('/m.ts', source).body).toBe(source.replace('// explanation', ''))
    expect(parseModule('/m.ts', notice + source).body).toBe(notice + source)
    expect(parseModule('/dep.js', source, '/', true).body).toBe(source)
  })

  it('drops a leading hashbang and source map comments, and keeps the same text in strings and templates', async () => {
    const literal = '\n//# sourceMappingURL=keep.map\n#!keep\n'
    const source = [
      '#!/usr/bin/env node',
      'const t = `',
      '//# sourceMappingURL=keep.map',
      '#!keep',
      '`',
      'const u = `${t}',
      '//# sourceMappingURL=keep.map',
      '#!keep',
      '`',
      "const s = '\\",
      '//# sourceMappingURL=keep.map\\',
      "'",
      'export { t, u, s }',
      '//# sourceMappingURL=drop.map',
      '',
    ].join('\n')
    const parsed = parseModule('/m.mjs', source)
    expect(parsed.body).not.toContain('/usr/bin/env')
    expect(parsed.body).not.toContain('drop.map')
    expect(parsed.body.split('\n')).toHaveLength(source.split('\n').length)
    const module: unknown = await import(
      `data:text/javascript,${encodeURIComponent(`${parsed.body}\nexport default [t, u, s]`)}`
    )
    expect(module).toMatchObject({ default: [literal, literal + literal, '//# sourceMappingURL=keep.map'] })
    expect(parseModule('/n.mjs', 'const a = 1\nexport {\n//# sourceMappingURL=n.map\na }\n').body).toBe(
      'const a = 1\n\n',
    )
    // A `/` after a postfix `++` or `--` divides, so the template after it is still a template.
    const counted = parseModule(
      '/c.mjs',
      'let n = 4\nlet m = 4\nexport const v = [n++ / 2, `\n  //# sourceMappingURL=keep.map\n`, m-- / 2, `\n  //# sourceMappingURL=keep.map\n`]\n',
    )
    const values: unknown = await import(`data:text/javascript,${encodeURIComponent(`${counted.body}\nexport { v }`)}`)
    const kept = '\n  //# sourceMappingURL=keep.map\n'
    expect(values).toMatchObject({ v: [2, kept, 2, kept] })
    // After `n++ +`, a string, or a prefix `++`, the `/` starts a regular expression.
    const regExps = parseModule(
      '/r.mjs',
      [
        'let n = 1',
        'const o = { return: 4 }',
        'export const w = [',
        '  n+++/`/.source.length, `\n  //# sourceMappingURL=keep.map\n`,',
        '  "+"+/`/.source, `\n  //# sourceMappingURL=keep.map\n`,',
        '  ++/`/.lastIndex, `\n  //# sourceMappingURL=keep.map\n`,',
        '  o.return++ / 2, `\n  //# sourceMappingURL=keep.map\n`,',
        ']',
        '',
      ].join('\n'),
    )
    const read: unknown = await import(`data:text/javascript,${encodeURIComponent(`${regExps.body}\nexport { w }`)}`)
    expect(read).toMatchObject({ w: [2, kept, '+`', kept, 1, kept, 2, kept] })
    // After a line break, `++` is a prefix, so the `/` after it starts a regular expression.
    const prefixed = parseModule(
      '/p.mjs',
      [
        'let n = 1',
        'n',
        '++/`/.lastIndex',
        '"."',
        'void /`/.source',
        'export const z = `\n  //# sourceMappingURL=keep.map\n`',
        '',
      ].join('\n'),
    )
    const next: unknown = await import(`data:text/javascript,${encodeURIComponent(prefixed.body + '\nexport { z }')}`)
    expect(next).toMatchObject({ z: kept })
  })

  it.each(['\n', '\r\n', '\r', '\u2028', '\u2029'])(
    'preserves continued strings and the code after directives with line ending %j',
    async (lineEnd) => {
      const source = [
        '#!/usr/bin/env node',
        "const text = '\\",
        "//# sourceMappingURL=keep.map'",
        '//# sourceMappingURL=drop.map',
        'export const value = text',
      ].join(lineEnd)
      const parsed = parseModule('/m.mjs', source)
      expect(parsed.exports.get('value')).toBe('value')
      expect(parsed.body).not.toContain('drop.map')
      const result: unknown = await import(
        `data:text/javascript,${encodeURIComponent(parsed.body + '\nexport { value }')}`
      )
      expect(result).toMatchObject({ value: '//# sourceMappingURL=keep.map' })
    },
  )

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

  it('runs a module only a dynamic import() reaches on its first call, and once', async () => {
    const dir = await tempDir()
    await write(dir, {
      ...packageFiles(
        'engine',
        { '.': './index.js' },
        {
          'index.js': [
            "import { log } from './log.js'",
            "export const open = () => import('./gpu.js').then((gpu) => gpu.device)",
            "export const broken = () => import('./broken.js')",
            'export { log }',
          ].join('\n'),
          'log.js': 'export const log = [];',
          // It imports the module that loads it, as a WebGPU chunk imports the runtime.
          'gpu.js':
            "import { log } from './index.js'\nimport { name } from './shader.js'\nlog.push('gpu')\nexport const device = { name }",
          'shader.js': "import { log } from './log.js'\nlog.push('shader')\nexport const name = 'fake'",
          'broken.js': "throw new Error('no chunk')",
        },
      ),
      'src/index.ts': "export { broken, log, open } from 'engine'\n",
    })
    const { text } = bundle(join(dir, 'src/index.ts'), dir)
    expect(moduleImports(text)).toEqual([])
    await writeFile(join(dir, 'out.mjs'), text)
    const built = await import(pathToFileURL(join(dir, 'out.mjs')).href)
    expect(built.log).toEqual([])
    const [first, second] = await Promise.all([built.open(), built.open()])
    expect(first).toEqual({ name: 'fake' })
    expect(second).toBe(first)
    expect(built.log).toEqual(['shader', 'gpu'])
    await expect(built.broken()).rejects.toThrow('no chunk')
  })

  it('leaves out what nothing reads of a package with `"sideEffects": false`, and nothing of any other', async () => {
    const files = {
      'index.js': [
        "import { load } from './load.js'",
        "import { define } from './define.js'",
        "import * as extra from './extra.js'",
        "import './effect.js'",
        "export * from './star.js'",
        'export { define, extra, load }',
      ].join('\n'),
      'load.js':
        "import { ran } from './ran.js'\nran.push('load')\nexport const load = () => ran\nexport const spare = 1",
      'ran.js': 'export const ran = [];',
      'define.js':
        "import { ran } from './ran.js'\nran.push('define')\nexport const define = () => import('./late.js')",
      'late.js': "export const late = 'late chunk'",
      'extra.js': "import { ran } from './ran.js'\nran.push('extra')\nexport const extra = 1",
      'effect.js': "import { ran } from './ran.js'\nran.push('effect')",
      'star.js':
        "import { ran } from './ran.js'\nran.push('star')\nexport const star = 'a star'\nexport const other = 2",
    }
    const load = async (sideEffects: unknown, entry: string) => {
      const dir = await tempDir()
      await write(dir, {
        ...packageFiles('engine', './index.js', files),
        'node_modules/engine/package.json': JSON.stringify({ name: 'engine', exports: './index.js', sideEffects }),
        // The package's own module runs even though nothing reads from it.
        'src/own.ts': "import { load } from 'engine'\nload().push('own')\nexport const unread = 1\n",
        'src/index.ts': `import './own.ts'\n${entry}\n`,
      })
      const { text, packages } = bundle(join(dir, 'src/index.ts'), dir)
      expect(packages).toEqual([join(dir, 'node_modules/engine')])
      await writeFile(join(dir, 'out.mjs'), text)
      const built = await import(pathToFileURL(join(dir, 'out.mjs')).href)
      return { text, built }
    }

    const small = await load(false, "export { load } from 'engine'")
    expect(small.built.load()).toEqual(['load', 'own'])
    expect(small.text).not.toMatch(/late chunk|__gpuEngineLazy|a star/u)

    const starred = await load(false, "export { load, star } from 'engine'")
    expect(starred.built.load()).toEqual(['load', 'star', 'own'])
    expect(starred.built.star).toBe('a star')

    const whole = await load(false, "import * as engine from 'engine'\nexport { engine }")
    expect(Object.keys(whole.built.engine).toSorted()).toEqual(['define', 'extra', 'load', 'other', 'star'])
    expect(whole.built.engine.extra).toEqual({ extra: 1 })
    expect(await whole.built.engine.define()).toEqual({ late: 'late chunk' })

    // Without `false`, a list included, every module runs, in import order.
    for (const sideEffects of [undefined, true, ['./effect.js']]) {
      const kept = await load(sideEffects, "export { load } from 'engine'")
      expect(kept.built.load()).toEqual(['load', 'define', 'extra', 'effect', 'star', 'own'])
    }
  })

  it('runs every module a dynamic import reaches, once and in import order, even when nothing reads from it', async () => {
    const dir = await tempDir()
    const step = `import { ran } from './ran.js'\nran.push('NAME')\nexport const NAME = 'NAME'\n`
    await write(dir, {
      ...packageFiles('engine', './index.js', {
        'index.js': "export { ran } from './ran.js'\nexport const load = () => import('./late.js')\n",
        'ran.js': 'export const ran = []\n',
        'late.js':
          "import './bare.js'\nimport { ran } from './ran.js'\nexport { x } from './outer.js'\nexport * from './star.js'\nran.push('late')\n",
        'outer.js': "export { x } from './inner.js'\n",
        'inner.js': "export { y } from './y.js'\nexport { x } from './x.js'\n",
        'bare.js': step.replaceAll('NAME', 'bare'),
        'star.js': step.replaceAll('NAME', 'star'),
        'x.js': step.replaceAll('NAME', 'x'),
        'y.js': step.replaceAll('NAME', 'y'),
      }),
      'src/index.ts': "export { load, ran } from 'engine'\n",
    })
    await writeFile(join(dir, 'out.mjs'), bundle(join(dir, 'src/index.ts'), dir).text)
    const built = await import(pathToFileURL(join(dir, 'out.mjs')).href)
    expect(built.ran).toEqual([])
    expect(await built.load()).toEqual({ star: 'star', x: 'x' })
    await built.load()
    expect(built.ran).toEqual(['bare', 'y', 'x', 'star', 'late'])
  })

  it('keeps an export whose name is `*` in a module that is imported dynamically', async () => {
    const dir = await tempDir()
    await write(dir, {
      ...packageFiles('engine', './index.js', {
        'index.js': "export const load = () => import('./late.js')\n",
        'late.js': "const x = 1\nexport { x as '*' }\nexport const other = 2\n",
      }),
      'src/index.ts': "export { load } from 'engine'\n",
    })
    await writeFile(join(dir, 'out.mjs'), bundle(join(dir, 'src/index.ts'), dir).text)
    const built = await import(pathToFileURL(join(dir, 'out.mjs')).href)
    expect(await built.load()).toEqual({ '*': 1, other: 2 })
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

  it('resolves a package subpath as Node does: exact keys, then the longest `*` pattern, and `null` blocks', async () => {
    const dir = await tempDir()
    await write(dir, {
      ...packageFiles('only', { './foo': './foo.js' }, { 'foo.js': 'export const foo = 1;' }),
      ...packageFiles(
        'pat',
        {
          '.': './index.js',
          './*': { browser: './browser/*.js', default: './lib/*.js' },
          './deep/*': './deep/*.js',
          './raw/*': './raw/*',
          './exact': './exact.js',
          './internal/*': null,
          './server/*': { browser: null, default: './server/*.js' },
          './up': './../outside.js',
        },
        {
          'index.js': 'export const root = 0;',
          'browser/foo.js': "export const foo = 'browser';",
          'lib/foo.js': "export const foo = 'lib';",
          'deep/a/b.js': 'export const ab = 2;',
          'deep/cash$$.js': 'export const cash = 7;',
          'exact.js': 'export const exact = 3;',
          'internal/x.js': 'export const x = 4;',
          'browser/internal/x.js': 'export const x = 4;',
          'raw/folder/index.js': 'export const x = 4;',
          'server/x.js': 'export const x = 4;',
        },
      ),
      ...packageFiles('mixed', { '.': './index.js', import: './index.js' }, { 'index.js': 'export const m = 5;' }),
      'outside.js': 'export const outside = 6;',
      'src/index.ts': [
        "import { foo } from 'only/foo'",
        "import { root } from 'pat'",
        "import { foo as patFoo } from 'pat/foo'",
        "import { ab } from 'pat/deep/a/b'",
        "import { cash } from 'pat/deep/cash$$'",
        "import { exact } from 'pat/exact'",
        'export const values = [foo, root, patFoo, ab, exact, cash]',
        '',
      ].join('\n'),
      'src/root.ts': "import { foo } from 'only'\nexport const y = foo\n",
      'src/blocked.ts': "import { x } from 'pat/internal/x'\nexport const y = x\n",
      'src/server.ts': "import { x } from 'pat/server/x'\nexport const y = x\n",
      'src/up.ts': "import { outside } from 'pat/up'\nexport const y = outside\n",
      'src/escape.ts': "import { outside } from 'pat/../../outside'\nexport const y = outside\n",
      'src/mixed.ts': "import { m } from 'mixed'\nexport const y = m\n",
      'src/folder.ts': "import { x } from 'pat/raw/folder'\nexport const y = x\n",
    })
    const { text } = bundle(join(dir, 'src/index.ts'), dir)
    await writeFile(join(dir, 'out.mjs'), text)
    const built: Readonly<Record<string, unknown>> = await import(pathToFileURL(join(dir, 'out.mjs')).href)
    expect(built.values).toEqual([1, 0, 'browser', 2, 3, 7])
    expect(failureOf(() => bundle(join(dir, 'src/root.ts'), dir))).toBe(
      'BUILD_IMPORT_UNRESOLVED: src/root.ts: only exports no `.` for import',
    )
    for (const entry of ['blocked', 'server', 'up', 'escape', 'mixed', 'folder']) {
      expect(codeOf(() => bundle(join(dir, `src/${entry}.ts`), dir))).toBe('BUILD_IMPORT_UNRESOLVED')
    }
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

async function emitDeclarations(name: string, source: readonly string[]) {
  const pkg = await tempDir()
  await write(pkg, {
    'package.json': JSON.stringify({ name, type: 'module', exports: { types: './dist/index.d.mts' } }),
    'src/index.ts': `${source.join('\n')}\n`,
  })
  const text = declarations(join(pkg, 'src/index.ts'), pkg)
  const appErrors = async (app: readonly string[]) => {
    await write(pkg, { 'dist/index.d.mts': text })
    return consumerErrors(pkg, name, `${app.join('\n')}\n`, ['es2023'])
  }
  return { text, appErrors }
}

async function modulePackage(files: Readonly<Record<string, string>>): Promise<string> {
  const pkg = await tempDir()
  await write(pkg, { 'package.json': '{ "type": "module" }\n', ...files })
  return pkg
}

const declarationFailure = (pkg: string, entry = 'src/index.ts'): string | undefined =>
  failureOf(() => declarations(join(pkg, entry), pkg))

describe('declarations', () => {
  it('declares what a conditional type, a mapped type and a default expression name, so a strict app typechecks', async () => {
    const { appErrors } = await emitDeclarations('shapes', [
      'interface Hidden { readonly size: number }',
      'interface Yes { readonly yes: true }',
      'interface No { readonly no: true }',
      'export type Check<T> = T extends Hidden ? Yes : No',
      'export type Sizes<T> = { readonly [K in keyof T]: Hidden }',
      'const make = (): { readonly hidden: Hidden } => ({ hidden: { size: 1 } })',
      'export default make()',
    ])
    const app = [
      "import shapes from 'shapes'",
      "import type { Check, Sizes } from 'shapes'",
      'export const size: number = shapes.hidden.size',
      'export const yes: Check<{ size: 2 }> = { yes: true }',
      'export const no: Check<string> = { no: true }',
      'export const sizes: Sizes<{ a: 1 }> = { a: { size: 3 } }',
    ]
    expect(await appErrors(app)).toEqual([])
  })

  it('declares every overload of a method, an optional one as optional, generic and inherited ones too', async () => {
    const { text, appErrors } = await emitDeclarations('methods', [
      'interface Base<T> { pick?(value: T): T; pick?(value: T[]): T }',
      'export interface Labels extends Base<string> {',
      '  run?(x: string): number',
      '  run?(x: number): string',
      '  map?<U>(fn: (label: string) => U): U[]',
      '  size(): number',
      '  size(scale: number): number',
      '  readonly done?: () => void',
      '}',
      'export function labels(): Labels { return { size: () => 0 } }',
    ])
    expect(text).toContain(
      'interface Labels {\n' +
        '  run?(x: string): number;\n' +
        '  run?(x: number): string;\n' +
        '  map?<U>(fn: (label: string) => U): U[];\n' +
        '  size(): number;\n' +
        '  size(scale: number): number;\n' +
        '  readonly done?: (() => void) | undefined;\n' +
        '  pick?(value: string): string;\n' +
        '  pick?(value: string[]): string;\n' +
        '}',
    )
    const app = [
      "import { labels } from 'methods'",
      "import type { Labels } from 'methods'",
      'export const empty: Labels = { size: () => 0 }',
      "export const count: number | undefined = labels().run?.('cat')",
      'export const name: string | undefined = labels().run?.(1)',
      'export const lengths: number[] | undefined = labels().map?.((label) => label.length)',
      'export const scaled: number = labels().size(2)',
      "export const picked: string | undefined = labels().pick?.(['a'])",
    ]
    expect(await appErrors(app)).toEqual([])
  })

  it('declares a type that only a generic default, a type predicate or a `this` parameter names', async () => {
    const { appErrors } = await emitDeclarations('hidden', [
      "type Label = 'cat' | 'dog'",
      'interface Cat { meow(): void }',
      'interface Owner { name: string }',
      'export interface Labels {',
      '  run?<T = Label>(): T',
      '  run?(value: number): string',
      '  isCat(value: unknown): value is Cat',
      '  rename(this: Owner, name: string): void',
      '}',
      'export function labels(): Labels { return { isCat: (value): value is Cat => value === null, rename() {} } }',
    ])
    const app = [
      "import { labels } from 'hidden'",
      "export const label: 'cat' | 'dog' | undefined = labels().run?.()",
      'export const cat: boolean = labels().isCat(1)',
    ]
    expect(await appErrors(app)).toEqual([])
  })

  it('declares an anonymous default export beside a named `_default` export', async () => {
    const { appErrors } = await emitDeclarations('both', [
      "export const _default = 'named'",
      'export default { size: 1 }',
    ])
    const app = [
      "import both, { _default } from 'both'",
      'export const size: number = both.size',
      "export const named: 'named' = _default",
    ]
    expect(await appErrors(app)).toEqual([])
  })

  it('BUILD_SOURCE_UNSUPPORTED for an anonymous default export re-exported under another name', async () => {
    const pkg = await modulePackage({
      'src/model.ts': 'export default { size: 1 }\n',
      'src/index.ts': "export { default as prediction } from './model.ts'\n",
      'src/imported.ts': "import model from './model.ts'\nexport { model as prediction }\n",
    })
    const message =
      'BUILD_SOURCE_UNSUPPORTED: src/index.ts exports `prediction`, an anonymous default export under another name, ' +
      'which the declarations cannot name; give the default a name where it is declared'
    expect(declarationFailure(pkg)).toBe(message)
    expect(declarationFailure(pkg, 'src/imported.ts')).toBe(message.replace('index', 'imported'))
  })

  it("BUILD_TYPES_FAILED for an error the package's own tsc reports from declaration emit", async () => {
    const compilerOptions = {
      module: 'esnext',
      moduleResolution: 'bundler',
      strict: true,
      types: [],
      declaration: true,
      noEmit: true,
    }
    const pkg = await modulePackage({
      'tsconfig.json': JSON.stringify({ compilerOptions, include: ['src'] }),
      'src/hidden.ts': 'interface Hidden { readonly size: number }\nexport const make = (): Hidden => ({ size: 1 })\n',
      'src/index.ts': "import { make } from './hidden'\nexport const made = make()\n",
    })
    expect(typeErrors(pkg)).toEqual([expect.stringMatching(/src\/index\.ts: TS4023 /u)])
    expect(declarationFailure(pkg)).toMatch(
      /^BUILD_TYPES_FAILED: 1 type error\(s\) in the package; the first: src\/index\.ts:2: TS4023 /u,
    )
  })

  it('BUILD_SOURCE_UNSUPPORTED when the written file would not typecheck, such as a key that is a local symbol', async () => {
    const pkg = await modulePackage({
      'src/index.ts': "const key: unique symbol = Symbol('key')\nexport const box = { [key]: 1 }\n",
    })
    expect(declarationFailure(pkg)).toBe(
      'BUILD_SOURCE_UNSUPPORTED: src/index.ts exports a type that dist/index.d.mts cannot declare, so the file would ' +
        "not typecheck (1 error(s); the first: dist/index.d.mts:4: TS2304 Cannot find name 'key'.)",
    )
  })

  it('keeps every key: a well-known symbol as that symbol, declared or inherited, and a string as that string', async () => {
    const { text, appErrors } = await emitDeclarations('keys', [
      'interface Tagged { readonly [Symbol.toStringTag]: string }',
      'export interface Labels extends Tagged {',
      '  [Symbol.iterator](): Iterator<string>',
      '  [Symbol.asyncIterator](): AsyncIterator<string>',
      "  readonly '__@iterator@8': number",
      "  '[Symbol.iterator]': 'text'",
      '}',
      "export function labels(): Labels { throw new Error('declarations only') }",
    ])
    expect(text).toContain('  [Symbol.iterator](): Iterator<string, any, any>;\n')
    expect(text).toContain('  [Symbol.asyncIterator](): AsyncIterator<string, any, any>;\n')
    expect(text).toContain('  readonly [Symbol.toStringTag]: string;\n')
    expect(text).toContain('  readonly "__@iterator@8": number;\n')
    expect(text).toContain('  "[Symbol.iterator]": \'text\';\n')
    expect(text).not.toMatch(/"__@(?!iterator@8")/u)
    const app = [
      "import { labels } from 'keys'",
      'export const values: string[] = [...labels()]',
      'for await (const value of labels()) values.push(value)',
      'export const tag: string = labels()[Symbol.toStringTag]',
      "export const lookalike: number = labels()['__@iterator@8']",
      "export const bracketed: 'text' = labels()['[Symbol.iterator]']",
    ]
    expect(await appErrors(app)).toEqual([])
  })

  it('BUILD_SOURCE_UNSUPPORTED for an interface member keyed by a symbol the package does not export', async () => {
    const pkg = await modulePackage({
      'src/index.ts': "const key: unique symbol = Symbol('key')\nexport interface Box { [key]: number }\n",
    })
    const shadowed = await modulePackage({
      'src/symbols.ts': "export const iterator: unique symbol = Symbol('iterator')\n",
      'src/index.ts': "import * as Symbol from './symbols.ts'\nexport interface Box { [Symbol.iterator]: number }\n",
    })
    const message =
      'BUILD_SOURCE_UNSUPPORTED: src/index.ts exports `Box`, which has a member keyed by the symbol `key` ' +
      'that dist/index.d.mts cannot name; key it by a string or a well-known symbol such as `Symbol.iterator`'
    expect(declarationFailure(pkg)).toBe(message)
    expect(declarationFailure(shadowed)).toBe(message.replace('`key`', '`iterator`'))
    // A namespace named `global` that a module exports is not `declare global`.
    await write(shadowed, {
      'src/symbols.ts': 'export declare namespace global { const iterator: unique symbol }\n',
      'src/index.ts':
        "import { global as Symbol } from './symbols.ts'\nexport interface Box { [Symbol.iterator]: number }\n",
    })
    expect(declarationFailure(shadowed)).toBe(message.replace('`key`', '`iterator`'))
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

  it.each(heads)('a %s package ships the retrieve chunk of gpu-engine only when its head runs it', async (head) => {
    const dir = join(await tempDir(), 'demo')
    await scaffold(dir, 'demo', head)
    await installEngine(dir)
    // gpu-engine as it is packed: what only a retrieve head runs is the chunk `dist/retrieve.mjs`, and no other file.
    const engine = 'node_modules/gpu-engine'
    const specifier = head === 'pooled' ? 'engine-alias' : 'gpu-engine'
    if (specifier === 'engine-alias') await symlink(join(dir, engine), join(dir, 'node_modules', specifier))
    await write(dir, {
      [`${engine}/package.json`]: JSON.stringify({
        name: 'gpu-engine',
        type: 'module',
        exports: { '.': { types: './src/index.ts', import: './dist/index.mjs' } },
      }),
      [`${engine}/dist/index.mjs`]:
        "import { rank } from './retrieve.mjs'\nimport { other } from './retrieve-Ab1_cD2-.mjs'\n" +
        'export const loadModel = () => rank()\nexport const availability = () => other()\n',
      'node_modules/nested/package.json': JSON.stringify({ name: 'nested', exports: './index.mjs' }),
      'node_modules/nested/index.mjs': "import 'gpu-engine'\n",
      [`node_modules/nested/${engine}/package.json`]: JSON.stringify({ name: 'gpu-engine', exports: './index.mjs' }),
      [`node_modules/nested/${engine}/index.mjs`]: 'export const nested = true',
      [`${engine}/dist/retrieve.mjs`]: "export const rank = () => 'ranked'\n",
      [`${engine}/dist/retrieve-Ab1_cD2-.mjs`]: "export const other = () => 'kept'\n",
      'src/index.ts':
        `import 'nested'\nimport { availability, loadModel } from '${specifier}'\n` +
        'export const load: unknown = loadModel\nexport const other: unknown = availability\n',
    })
    await build(await loadProject(dir))
    const built: { load(): unknown; other(): unknown } = await import(pathToFileURL(join(dir, 'dist/index.mjs')).href)
    expect(built.other()).toBe('kept')
    if (head === 'retrieve') expect(built.load()).toBe('ranked')
    else expect(() => built.load()).toThrow('RUN_HEAD_MISSING')
    const text = await readFile(join(dir, 'dist/index.mjs'), 'utf8')
    expect(text.includes('ranked')).toBe(head === 'retrieve')
  })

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

  it.each([
    { declaration: true, declarationMap: true },
    { composite: true, declarationMap: true },
    { declaration: true, emitDeclarationOnly: true, declarationDir: 'types', noEmit: false },
  ])(
    "builds with the package's emit options %o, which its own tsc accepts, and its declarations typecheck",
    async (options) => {
      const dir = join(await tempDir(), 'demo')
      await scaffold(dir, 'demo', 'pooled')
      await installEngine(dir)
      const config: { compilerOptions: Record<string, unknown> } = JSON.parse(
        await readFile(join(dir, 'tsconfig.json'), 'utf8'),
      )
      Object.assign(config.compilerOptions, options)
      await write(dir, { 'tsconfig.json': JSON.stringify(config) })
      expect(typeErrors(dir)).toEqual([])

      const out: string[] = []
      const code = await main(['build'], {
        cwd: dir,
        print: (line) => out.push(line),
        printError: (line) => out.push(line),
      })
      expect(out.join('\n')).toMatch(/^wrote dist\/index\.d\.mts \(\d+ bytes, \d+ Brotli bytes\)$/mu)
      expect(code).toBe(0)
      const app = [
        "import { load } from 'demo'",
        "import type { Loaded } from 'demo'",
        "const model: Loaded = await load({ backend: 'cpu' })",
        'export const backend: string = model.inspect().backend',
        '',
      ].join('\n')
      expect(await consumerErrors(dir, 'demo', app, ['es2023'])).toEqual([])
    },
    60_000,
  )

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

  it('an export iterable through `[Symbol.iterator]()` builds, spreads at runtime and spreads in a strict app', async () => {
    const dir = join(await tempDir(), 'demo')
    await scaffold(dir, 'demo', 'pooled')
    await installEngine(dir)
    const entry = join(dir, 'src/index.ts')
    await writeFile(
      entry,
      `${await readFile(entry, 'utf8')}\nexport interface Labels { [Symbol.iterator](): Iterator<string> }\n` +
        "export function labels(): Labels { return ['cat', 'dog'] }\n",
    )
    expect(typeErrors(dir)).toEqual([])

    const out: string[] = []
    const code = await main(['build'], {
      cwd: dir,
      print: (line) => out.push(line),
      printError: (line) => out.push(line),
    })
    expect(out.join('\n')).toMatch(/^wrote dist\/index\.d\.mts \(\d+ bytes, \d+ Brotli bytes\)$/mu)
    expect(code).toBe(0)
    expect(await readFile(join(dir, 'dist/index.d.mts'), 'utf8')).toContain(
      'interface Labels {\n  [Symbol.iterator](): Iterator<string, any, any>;\n}',
    )
    const built: { labels(): Iterable<string> } = await import(pathToFileURL(join(dir, 'dist/index.mjs')).href)
    expect([...built.labels()]).toEqual(['cat', 'dog'])
    const app = "import { labels } from 'demo'\nexport const values: string[] = [...labels()]\n"
    expect(await consumerErrors(dir, 'demo', app, ['es2023'])).toEqual([])
  }, 60_000)
})
