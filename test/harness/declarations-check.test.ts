// SPEC.md section 6, Build: checkDeclarations still enforces strict, exactOptionalPropertyTypes and skipLibCheck: false
// on dist/index.d.mts when reusing default library SourceFiles and setting skipDefaultLibCheck: true, and async
// build() checks preserve error order and byte-identical outputs.

import { cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import ts from 'typescript'
import { afterAll, describe, expect, it } from 'vite-plus/test'
import { GpuEngineError } from '../../src/errors.ts'
import { build, bundle, licenceHeader } from '../../src/harness/build.ts'
import { checkDeclarations, declarations } from '../../src/harness/declarations.ts'
import { brotliSize, brotliSizeAsync } from '../../src/harness/gate.ts'
import { loadProject } from '../../src/harness/project.ts'
import { scaffold } from '../../src/harness/scaffold.ts'

const repo = join(import.meta.dirname, '../..')
const temps: string[] = []

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-decl-check-'))
  temps.push(dir)
  return dir
}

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

function failureOf(fn: () => unknown): string | undefined {
  try {
    fn()
  } catch (error) {
    return error instanceof GpuEngineError ? `${error.diagnostic.code}: ${error.diagnostic.message}` : String(error)
  }
  return undefined
}

async function asyncFailureOf(fn: () => Promise<unknown>): Promise<string | undefined> {
  try {
    await fn()
  } catch (error) {
    return error instanceof GpuEngineError ? `${error.diagnostic.code}: ${error.diagnostic.message}` : String(error)
  }
  return undefined
}

describe('checkDeclarations', () => {
  it('still rejects undeclared types, unexported symbols, bad global augmentations, strict and exactOptionalPropertyTypes errors when reusing default libs', async () => {
    const dir = await tempDir()
    const entry = join(dir, 'src', 'index.ts')
    await mkdir(join(dir, 'src'), { recursive: true })
    await writeFile(entry, 'export const ok = 1\n')
    const { options } = ts.convertCompilerOptionsFromJson(
      {
        target: 'es2023',
        lib: ['es2023', 'dom'],
        module: 'nodenext',
        moduleResolution: 'nodenext',
        strict: true,
        noEmit: true,
        types: [],
      },
      dir,
    )
    const sourceProgram = ts.createProgram([entry], options)
    expect(sourceProgram.getSourceFiles().some((source) => sourceProgram.isSourceFileDefaultLibrary(source))).toBe(true)

    const cases: readonly { readonly name: string; readonly text: string; readonly code: string }[] = [
      {
        name: 'undeclared type',
        text: 'declare const value: MissingType;\nexport { value };\n',
        code: 'TS2304',
      },
      {
        name: 'unexported symbol',
        text: 'declare const box: { [localKey]: number };\nexport { box };\n',
        code: 'TS2304',
      },
      {
        name: 'bad global augmentation conflicting with Array',
        text: 'declare global {\n  interface Array<T> {\n    length: string;\n  }\n}\nexport {};\n',
        code: 'TS2717',
      },
      {
        name: 'bad global augmentation naming an undeclared type',
        text: 'declare global {\n  const brokenGlobal: MissingGlobal;\n}\nexport {};\n',
        code: 'TS2304',
      },
      {
        name: 'exactOptionalPropertyTypes violation',
        text: 'interface Base { readonly count?: number; }\ninterface Sub extends Base { readonly count?: number | undefined; }\nexport type { Base, Sub };\n',
        code: 'TS2430',
      },
      {
        name: 'strict noImplicitAny violation',
        text: 'declare function run(input): void;\nexport { run };\n',
        code: 'TS7006',
      },
    ]

    for (const item of cases) {
      const withReuse = failureOf(() => checkDeclarations(ts, dir, item.text, sourceProgram))
      const withoutReuse = failureOf(() => checkDeclarations(ts, dir, item.text))
      expect(withReuse, item.name).toMatch(new RegExp(`^BUILD_SOURCE_UNSUPPORTED: .*${item.code}`, 'u'))
      expect(withReuse, item.name).toBe(withoutReuse)
    }

    const valid = [
      'interface Ready { readonly target?: EventTarget; }',
      'declare function open(ready: Ready): Promise<Map<string, number>>;',
      'export { open };',
      'export type { Ready };',
      '',
    ].join('\n')
    expect(failureOf(() => checkDeclarations(ts, dir, valid, sourceProgram))).toBeUndefined()
  })

  it('reports own-file type errors while ignoring errors inside node_modules', async () => {
    const dir = await tempDir()
    await mkdir(join(dir, 'src'), { recursive: true })
    await mkdir(join(dir, 'node_modules/broken'), { recursive: true })
    await writeFile(join(dir, 'package.json'), '{ "type": "module" }\n')
    await writeFile(
      join(dir, 'node_modules/broken/package.json'),
      JSON.stringify({ name: 'broken', type: 'module', exports: { '.': { types: './index.d.ts' } } }),
    )
    // A deliberate type error inside node_modules alongside a valid export; own-file filtering ignores node_modules.
    await writeFile(
      join(dir, 'node_modules/broken/index.d.ts'),
      'export interface Good { readonly value: number }\nexport declare const bad: DoesNotExist;\n',
    )
    await writeFile(
      join(dir, 'tsconfig.json'),
      JSON.stringify({
        compilerOptions: {
          target: 'es2023',
          lib: ['es2023'],
          module: 'nodenext',
          moduleResolution: 'nodenext',
          strict: true,
          skipLibCheck: false,
          allowImportingTsExtensions: true,
          noEmit: true,
          types: [],
        },
      }),
    )
    await writeFile(join(dir, 'src/helper.ts'), 'export const count: number = 1\n')
    await writeFile(
      join(dir, 'src/index.ts'),
      "import type { Good } from 'broken'\nimport { count } from './helper.ts'\nexport const ok: Good = { value: count }\n",
    )
    expect(declarations(join(dir, 'src/index.ts'), dir)).toContain('declare const ok: Good;')

    // Now break an own file and verify BUILD_TYPES_FAILED still catches it.
    await writeFile(join(dir, 'src/helper.ts'), "export const count: number = 'bad'\n")
    expect(failureOf(() => declarations(join(dir, 'src/index.ts'), dir))).toMatch(
      /^BUILD_TYPES_FAILED: 1 type error\(s\) in the package; the first: src\/helper\.ts:1: TS2322 /u,
    )
  })
})

describe('async build pipeline', () => {
  it('produces byte-identical dist/index.mjs, dist/index.d.mts and brotliSizes matching synchronous helpers', async () => {
    const dir = join(await tempDir(), 'demo')
    await scaffold(dir, 'demo', 'retrieve')
    await installEngine(dir)

    const project = await loadProject(dir)
    const written = await build(project)
    const tableText = await readFile(join(dir, 'src/table.ts'), 'utf8')
    const moduleText = await readFile(join(dir, 'dist/index.mjs'), 'utf8')
    const declarationText = await readFile(join(dir, 'dist/index.d.mts'), 'utf8')

    // Compare against synchronous bundle() and declarations() directly.
    const entry = join(dir, 'src/index.ts')
    const bundled = bundle(entry, dir)
    expect(moduleText).toBe(licenceHeader(bundled.packages) + bundled.text)
    expect(declarationText).toBe(declarations(entry, dir))

    // Verify brotliSizeAsync matches brotliSize byte-for-byte for every written file.
    const expectedBrotli = [
      brotliSize(Buffer.from(tableText)),
      brotliSize(Buffer.from(moduleText)),
      brotliSize(Buffer.from(declarationText)),
    ]
    expect(written.map((file) => file.brotliBytes)).toEqual(expectedBrotli)
    expect(await brotliSizeAsync(Buffer.from(moduleText))).toBe(expectedBrotli[1])

    // A second build produces byte-identical outputs.
    const second = await build(project)
    expect(second).toEqual(written)
    expect(await readFile(join(dir, 'dist/index.mjs'), 'utf8')).toBe(moduleText)
    expect(await readFile(join(dir, 'dist/index.d.mts'), 'utf8')).toBe(declarationText)
  }, 60_000)

  it('reports syntax errors before declaration errors and never writes dist/ on failure', async () => {
    const dir = join(await tempDir(), 'demo')
    await scaffold(dir, 'demo', 'pooled')
    await installEngine(dir)
    // Both top-level await (syntax error once wrapped) and a type error in the same file.
    await writeFile(join(dir, 'src/index.ts'), "export const ready: number = await Promise.resolve('not a number')\n")
    const project = await loadProject(dir)
    const failure = await asyncFailureOf(() => build(project))
    expect(failure).toBe(
      'BUILD_SOURCE_UNSUPPORTED: src/index.ts uses top-level `await`, which the bundle cannot keep: each module runs ' +
        'inside a function. Move the `await` into an async function, such as the `load` the package exports',
    )
    await expect(readFile(join(dir, 'dist/index.mjs'))).rejects.toThrow()
    await expect(readFile(join(dir, 'dist/index.d.mts'))).rejects.toThrow()
  }, 60_000)
})
