// SPEC.md section 6, Build: how `gpu-engine build` puts dist/index.mjs and dist/index.d.mts in place. Both are written
// to temporary files beside their targets before either is renamed, so a failed write leaves the old pair. The file
// system calls are wrapped so a test can fail one write or one rename.

import { chmod, cp, mkdir, mkdtemp, readdir, readFile, realpath, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'
import { scaffold } from '../../src/harness/scaffold.ts'

/** The write or rename that fails while a test sets it (a path test, or nothing), and the error it fails with. */
const inject = vi.hoisted(() => ({
  write: undefined as ((path: string) => boolean) | undefined,
  rename: undefined as ((to: string) => boolean) | undefined,
  failure: (call: string, path: string) =>
    Object.assign(new Error(`ENOSPC: no space left on device, ${call} '${path}'`), { code: 'ENOSPC' }),
}))

vi.mock('node:fs/promises', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:fs/promises')>()
  return {
    ...actual,
    writeFile: ((path: Parameters<typeof actual.writeFile>[0], ...rest: unknown[]) => {
      if (typeof path === 'string' && inject.write?.(path) === true) {
        return Promise.reject(inject.failure('write', path))
      }
      return Reflect.apply(actual.writeFile, undefined, [path, ...rest])
    }) as typeof actual.writeFile,
    rename: ((from: Parameters<typeof actual.rename>[0], to: Parameters<typeof actual.rename>[1]) => {
      if (typeof to === 'string' && inject.rename?.(to) === true) return Promise.reject(inject.failure('rename', to))
      return actual.rename(from, to)
    }) as typeof actual.rename,
  }
})

const repo = join(import.meta.dirname, '../..')
const temps: string[] = []

afterEach(() => {
  inject.write = undefined
  inject.rename = undefined
})

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-build-write-'))
  temps.push(dir)
  return dir
}

/** A scaffolded pooled package with gpu-engine installed as its source, built once. */
async function builtPackage(): Promise<string> {
  const dir = join(await tempDir(), 'demo')
  await scaffold(dir, 'demo', 'pooled')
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
  expect(await build(dir)).toEqual({ code: 0, errors: '' })
  return dir
}

async function build(dir: string): Promise<{ code: number; errors: string }> {
  const errors: string[] = []
  const code = await main(['build'], { cwd: dir, print: () => {}, printError: (line) => errors.push(line) })
  return { code, errors: errors.join('\n') }
}

const outputs = (dir: string) =>
  Promise.all(['dist/index.mjs', 'dist/index.d.mts'].map((path) => readFile(join(dir, path), 'utf8')))

/** Adds an export to the shipped entry, so the next build changes both files. */
async function addRevision(dir: string): Promise<void> {
  const entry = join(dir, 'src/index.ts')
  await writeFile(entry, `${await readFile(entry, 'utf8')}\nexport const revision = 2\n`)
}

const isRoot = process.getuid?.() === 0

describe('gpu-engine build writes dist/', () => {
  it('a failed write leaves the old pair and unrelated files, removes its temporary files, and a retry builds', async () => {
    const dir = await builtPackage()
    await writeFile(join(dir, 'dist/notes.txt'), 'kept\n')
    const before = await outputs(dir)
    await addRevision(dir)

    inject.write = (path) => path.includes('index.d.mts')
    const failed = await build(dir)
    expect(failed.code).toBe(1)
    expect(failed.errors).toMatch(/^ENOSPC: /u)
    expect(await outputs(dir)).toEqual(before)
    expect((await readdir(join(dir, 'dist'))).toSorted()).toEqual(['index.d.mts', 'index.mjs', 'notes.txt'])

    inject.write = undefined
    expect(await build(dir)).toEqual({ code: 0, errors: '' })
    const [module, types] = await outputs(dir)
    expect(module).toContain('revision')
    expect(types).toContain('revision')
    expect((await readdir(join(dir, 'dist'))).toSorted()).toEqual(['index.d.mts', 'index.mjs', 'notes.txt'])
    await expect(readdir(join(dir, '.gpu-engine'))).rejects.toThrow()
  }, 60_000)

  it.skipIf(isRoot)(
    'a read-only dist/index.d.mts fails the build before either file changes',
    async () => {
      const dir = await builtPackage()
      const before = await outputs(dir)
      await addRevision(dir)
      await chmod(join(dir, 'dist/index.d.mts'), 0o444)

      const failed = await build(dir)
      expect(failed.code).toBe(1)
      expect(failed.errors).toMatch(/^EACCES: /u)
      expect(await outputs(dir)).toEqual(before)
      expect((await readdir(join(dir, 'dist'))).toSorted()).toEqual(['index.d.mts', 'index.mjs'])

      await chmod(join(dir, 'dist/index.d.mts'), 0o644)
      expect(await build(dir)).toEqual({ code: 0, errors: '' })
      expect((await outputs(dir))[1]).toContain('revision')
    },
    60_000,
  )

  it('a directory at dist/index.d.mts fails the build before dist/index.mjs changes', async () => {
    const dir = await builtPackage()
    const [module] = await outputs(dir)
    await addRevision(dir)
    await rm(join(dir, 'dist/index.d.mts'))
    await mkdir(join(dir, 'dist/index.d.mts'))

    const failed = await build(dir)
    expect(failed.code).toBe(1)
    expect(failed.errors).toMatch(/^EISDIR: /u)
    expect(await readFile(join(dir, 'dist/index.mjs'), 'utf8')).toBe(module)
    expect((await readdir(join(dir, 'dist'))).toSorted()).toEqual(['index.d.mts', 'index.mjs'])
  }, 60_000)

  it('a failure between the two renames leaves the new module beside the old declarations until a retry', async () => {
    const dir = await builtPackage()
    const [, types] = await outputs(dir)
    await addRevision(dir)

    inject.rename = (to) => to.endsWith('index.d.mts')
    expect((await build(dir)).code).toBe(1)
    const [newModule, oldTypes] = await outputs(dir)
    expect(newModule).toContain('revision')
    expect(oldTypes).toBe(types)
    expect((await readdir(join(dir, 'dist'))).toSorted()).toEqual(['index.d.mts', 'index.mjs'])

    inject.rename = undefined
    expect(await build(dir)).toEqual({ code: 0, errors: '' })
    expect((await outputs(dir))[1]).toContain('revision')
  }, 60_000)

  it('writes through a dist/ that links to another folder, and a file in it that links elsewhere', async () => {
    const dir = await builtPackage()
    const elsewhere = await realpath(await tempDir())
    await cp(join(dir, 'dist'), join(elsewhere, 'out'), { recursive: true })
    await rm(join(dir, 'dist'), { recursive: true })
    await symlink(join(elsewhere, 'out'), join(dir, 'dist'))
    await chmod(join(elsewhere, 'out/index.mjs'), 0o600)
    await rm(join(elsewhere, 'out/index.d.mts'))
    await symlink(join(elsewhere, 'types.d.mts'), join(elsewhere, 'out/index.d.mts'))
    await addRevision(dir)

    expect(await build(dir)).toEqual({ code: 0, errors: '' })
    expect(await readFile(join(elsewhere, 'out/index.mjs'), 'utf8')).toContain('revision')
    expect(await readFile(join(elsewhere, 'types.d.mts'), 'utf8')).toContain('revision')
    if (process.platform !== 'win32') expect((await stat(join(dir, 'dist/index.mjs'))).mode & 0o777).toBe(0o600)
    expect(await realpath(join(dir, 'dist/index.d.mts'))).toBe(join(elsewhere, 'types.d.mts'))
    expect((await readdir(join(elsewhere, 'out'))).toSorted()).toEqual(['index.d.mts', 'index.mjs'])
    expect((await readdir(elsewhere)).toSorted()).toEqual(['out', 'types.d.mts'])
  }, 60_000)

  it.skipIf(process.platform === 'win32')(
    'follows symlink directories before resolving .. in a dangling output link',
    async () => {
      const dir = await builtPackage()
      const elsewhere = await realpath(await tempDir())
      const declaration = join(dir, 'dist/index.d.mts')
      const unrelated = join(dir, 'dist/types.d.mts')
      await mkdir(join(elsewhere, 'child'))
      await symlink(join(elsewhere, 'child'), join(dir, 'dist/linked'))
      await writeFile(unrelated, 'kept\n')
      await rm(declaration)
      await symlink('linked/../types.d.mts', declaration)
      await addRevision(dir)

      expect(await build(dir)).toEqual({ code: 0, errors: '' })
      expect(await realpath(declaration)).toBe(join(elsewhere, 'types.d.mts'))
      expect(await readFile(declaration, 'utf8')).toContain('revision')
      expect(await readFile(unrelated, 'utf8')).toBe('kept\n')
    },
    60_000,
  )
})
