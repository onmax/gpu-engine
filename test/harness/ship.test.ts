import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { diagnostics } from '../../src/errors.ts'
import { brotliSize } from '../../src/harness/gate.ts'
import { loadProject } from '../../src/harness/project.ts'
import { checkShip } from '../../src/harness/ship.ts'

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const temps: string[] = []
const weights = Uint8Array.from({ length: 300 }, (_, index) => (index * 37) % 256)
const hex = Buffer.from(weights).toString('hex')

afterEach(() => {
  vi.unstubAllEnvs()
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-ship-'))
  temps.push(dir)
  return dir
}

interface Built {
  /** `ship` options written into the eval file; `null` leaves the eval without them. */
  readonly ship?: { brotliBytes: number; files: string[] } | null
  readonly manifest?: Record<string, unknown>
  /** Files under the package, relative path to text. */
  readonly files?: Record<string, string>
  readonly promoted?: boolean
}

/** A copy of the fixture package, built: package.json, dist/index.mjs holding the weights, `ship` in the eval. */
async function built(options: Built = {}): Promise<string> {
  const dir = await tempDir()
  await cp(fixture, dir, { recursive: true })
  const ship = options.ship === undefined ? { brotliBytes: 10_000, files: ['dist/index.mjs'] } : options.ship
  if (ship !== null) {
    const evalFile = join(dir, 'tag.eval.ts')
    const source = await readFile(evalFile, 'utf8')
    const anchor = 'parity: { tolerance: 1e-3 },'
    expect(source).toContain(anchor)
    await writeFile(evalFile, source.replace(anchor, `${anchor}\n  ship: ${JSON.stringify(ship)},`))
  }
  const manifest = options.manifest ?? { name: 'project-tag', version: '0.0.0', private: true, files: ['dist'] }
  await writeFile(join(dir, 'package.json'), JSON.stringify(manifest))
  if (options.promoted ?? true) {
    await mkdir(join(dir, 'weights'))
    await writeFile(join(dir, 'weights/project-tag.bin'), weights)
  }
  const files = options.files ?? {
    'dist/index.mjs': `const weightsHex = '${hex}'\nexport const size = weightsHex.length\n`,
  }
  for (const [path, text] of Object.entries(files)) {
    await mkdir(join(dir, path, '..'), { recursive: true })
    await writeFile(join(dir, path), text)
  }
  return dir
}

async function shipFindings(dir: string) {
  return checkShip(await loadProject(dir))
}

const codes = (found: { code: string }[]) => found.map(({ code }) => code)

describe('checkShip', { timeout: 60_000 }, () => {
  it('passes a built package that ships only its module, with the weights, within the budget', async () => {
    expect(await shipFindings(await built())).toEqual([])
  })

  it('SHIP_PACKAGE_INVALID: when package.json is missing or does not parse, or npm pack cannot run', async () => {
    const missing = await built()
    await rm(join(missing, 'package.json'))
    const [first] = await shipFindings(missing)
    expect(first).toMatchObject({ code: 'SHIP_PACKAGE_INVALID', message: 'package.json is missing' })
    expect(first?.why).toBe(diagnostics.SHIP_PACKAGE_INVALID.why)

    // Node cannot import the model file under a package.json that does not parse, so the project loads first.
    const broken = await built()
    const loaded = await loadProject(broken)
    await writeFile(join(broken, 'package.json'), '{\n')
    expect(await checkShip(loaded)).toMatchObject([
      { code: 'SHIP_PACKAGE_INVALID', message: 'package.json does not parse as JSON' },
    ])

    const dir = await built()
    const project = await loadProject(dir)
    vi.stubEnv('PATH', await tempDir())
    const found = await checkShip(project)
    expect(codes(found)).toEqual(['SHIP_PACKAGE_INVALID'])
    expect(found[0]?.message).toMatch(/^`npm pack --dry-run` failed: /u)
  })

  it('SHIP_DEPENDENCY_FOUND: for each runtime dependency field in package.json', async () => {
    const manifest = {
      name: 'project-tag',
      version: '0.0.0',
      private: true,
      files: ['dist'],
      dependencies: { 'left-pad': '1.3.0' },
      peerDependencies: { other: '1.0.0', third: '1.0.0' },
      devDependencies: { 'gpu-engine': '0.0.0' },
    }
    const found = await shipFindings(await built({ manifest }))
    expect(found.map(({ code, message, file }) => [code, message, file])).toEqual([
      ['SHIP_DEPENDENCY_FOUND', 'package.json has a `dependencies` field (1 entries)', 'package.json'],
      ['SHIP_DEPENDENCY_FOUND', 'package.json has a `peerDependencies` field (2 entries)', 'package.json'],
    ])
    expect(
      await shipFindings(await built({ manifest: { ...manifest, dependencies: {}, peerDependencies: undefined } })),
    ).toEqual([
      expect.objectContaining({ code: 'SHIP_DEPENDENCY_FOUND', message: expect.stringContaining('(0 entries)') }),
    ])
  })

  it('SHIP_DEPENDENCY_FOUND: for a shipped script that imports a module, with its line', async () => {
    const module = [
      `const weightsHex = '${hex}'`,
      "export const label = 'imported from somewhere'",
      "import { loadModel } from 'gpu-engine'",
      "export * from './other.mjs'",
      "import './side-effect.mjs'",
      "const later = () => import('webgpu')",
      'export { later, loadModel }',
      '',
    ].join('\n')
    const found = await shipFindings(await built({ files: { 'dist/index.mjs': module } }))
    expect(found.map(({ code, message, file, line }) => [code, message, file, line])).toEqual([
      [
        'SHIP_DEPENDENCY_FOUND',
        'dist/index.mjs imports `gpu-engine`; the shipped module must import nothing',
        'dist/index.mjs',
        3,
      ],
      [
        'SHIP_DEPENDENCY_FOUND',
        'dist/index.mjs imports `./other.mjs`; the shipped module must import nothing',
        'dist/index.mjs',
        4,
      ],
      [
        'SHIP_DEPENDENCY_FOUND',
        'dist/index.mjs imports `./side-effect.mjs`; the shipped module must import nothing',
        'dist/index.mjs',
        5,
      ],
      [
        'SHIP_DEPENDENCY_FOUND',
        'dist/index.mjs imports `webgpu`; the shipped module must import nothing',
        'dist/index.mjs',
        6,
      ],
    ])
  })

  it('SHIP_DEPENDENCY_FOUND: for imports, re-exports and require calls in a minified bundle', async () => {
    const module = [
      `const weightsHex='${hex}';import a from'gpu-engine';import{b as c}from"./chunk.mjs";export*from'./other.mjs';export{d}from"./d.mjs";import"./side.mjs";const e=require('webgpu'),f=await import("./lazy.mjs");`,
      'export{a,c,e,f}',
      '',
    ].join('\n')
    const found = await shipFindings(await built({ files: { 'dist/index.mjs': module } }))
    expect(found.map(({ code, message, line }) => [code, message, line])).toEqual(
      ['gpu-engine', './chunk.mjs', './other.mjs', './d.mjs', './side.mjs', 'webgpu', './lazy.mjs'].map((name) => [
        'SHIP_DEPENDENCY_FOUND',
        `dist/index.mjs imports \`${name}\`; the shipped module must import nothing`,
        1,
      ]),
    )
  })

  it('finds nothing in strings, template literals, regular expressions and comments that look like imports', async () => {
    const module = [
      `const weightsHex = '${hex}'`,
      'const a = "import x from \'gpu-engine\'"',
      'const b = \'export * from "./other.mjs"\'',
      "const c = `require('webgpu') ${'import(\"./lazy.mjs\")'}`",
      "// import y from 'gpu-engine'",
      "/* export { z } from './z.mjs'; require('fs') */",
      "const d = /import x from 'p'/u",
      "const e = { import: 1, require: 2, from: 'x' }",
      'const f = e.import + e.require',
      'export { a, b, c, d, e, f }',
      '',
    ].join('\n')
    expect(await shipFindings(await built({ files: { 'dist/index.mjs': module } }))).toEqual([])
  })

  it('SHIP_BUILD_STALE: when the package has promoted weights and no packed file holds them', async () => {
    const stale = await built({ files: { 'dist/index.mjs': "const weightsHex = ''\nexport { weightsHex }\n" } })
    expect(await shipFindings(stale)).toMatchObject([
      {
        code: 'SHIP_BUILD_STALE',
        message:
          'no packed file holds weights/project-tag.bin as lowercase hex, so the size check would measure a build without the promoted weights',
      },
    ])
    const unpromoted = await built({
      promoted: false,
      files: { 'dist/index.mjs': "const weightsHex = ''\nexport { weightsHex }\n" },
    })
    expect(await shipFindings(unpromoted)).toEqual([])
  })

  it('SHIP_FILE_NOT_ALLOWED: for each packed file that ship.files does not list; package.json is always allowed', async () => {
    const files = {
      'dist/index.mjs': `export const weightsHex = '${hex}'\n`,
      'dist/index.mjs.map': '{}\n',
      'README.md': '# project-tag\n',
      'notes/draft.txt': 'not shipped: outside `files`\n',
    }
    const found = await shipFindings(await built({ files }))
    expect(found.map(({ code, message, file }) => [code, message, file])).toEqual([
      ['SHIP_FILE_NOT_ALLOWED', 'npm pack ships README.md, which ship.files does not list', 'README.md'],
      [
        'SHIP_FILE_NOT_ALLOWED',
        'npm pack ships dist/index.mjs.map, which ship.files does not list',
        'dist/index.mjs.map',
      ],
    ])
    const listed = await built({
      files,
      ship: { brotliBytes: 10_000, files: ['README.md', 'dist/index.mjs', 'dist/index.mjs.map'] },
    })
    expect(await shipFindings(listed)).toEqual([])
  })

  it('SHIP_SIZE_EXCEEDED: when the packed files but package.json take more Brotli bytes than ship.brotliBytes', async () => {
    const module = `export const weightsHex = '${hex}'\n`
    const readme = '# project-tag\n'
    const bytes = brotliSize(new TextEncoder().encode(module)) + brotliSize(new TextEncoder().encode(readme))
    const files = { 'dist/index.mjs': module, 'README.md': readme }
    const at = await built({ files, ship: { brotliBytes: bytes, files: ['README.md', 'dist/index.mjs'] } })
    expect(await shipFindings(at)).toEqual([])
    const over = await built({ files, ship: { brotliBytes: bytes - 1, files: ['README.md', 'dist/index.mjs'] } })
    expect(await shipFindings(over)).toMatchObject([
      {
        code: 'SHIP_SIZE_EXCEEDED',
        message: `2 packed files: ${bytes} Brotli bytes, over ship.brotliBytes ${bytes - 1}`,
      },
    ])
  })

  it('runs only the package and dependency checks when the eval has no ship options', async () => {
    const files = {
      'dist/index.mjs': `export const weightsHex = '${hex}'\n`,
      'dist/extra.js': "import 'gpu-engine'\n",
    }
    const found = await shipFindings(await built({ ship: null, files }))
    expect(found.map(({ code, file }) => [code, file])).toEqual([['SHIP_DEPENDENCY_FOUND', 'dist/extra.js']])
  })
})
