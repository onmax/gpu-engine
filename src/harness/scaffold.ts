// `gpu-engine new`: writes a model package from the templates. Owner: N1. SPEC.md section 12.

import { existsSync } from 'node:fs'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, join, relative, resolve, sep } from 'node:path'
import { engineError } from '../errors.ts'
import { MODEL_NAME_PATTERN } from '../kit/plan.ts'
import type { CommandContext } from '../types.ts'

export type HeadKind = 'tag' | 'pooled' | 'retrieve'

const headKinds: readonly HeadKind[] = ['tag', 'pooled', 'retrieve']

/** The placeholder in template file names and contents that becomes the model name. */
const NAME = 'NEW_MODEL_NAME'
/** The placeholder in the template package.json that becomes the gpu-engine version range. */
const VERSION = 'GPU_ENGINE_VERSION'
const SKILL = 'skills/gpu-engine/SKILL.md'

/**
 * Template paths stored under another name and renamed on write: npm packing drops `.gitignore`, and a `.github`,
 * `package.json` or `tsconfig.json` in the templates folder would act on this repository's own tools.
 */
const renamed: ReadonlyMap<string, string> = new Map([
  ['gitignore', '.gitignore'],
  ['github', '.github'],
  ['package.template.json', 'package.json'],
  ['tsconfig.template.json', 'tsconfig.json'],
])

/** The installed gpu-engine package root: the nearest folder above this module holding `templates/common`. */
function packageRoot(): string {
  for (let dir = import.meta.dirname; ; dir = dirname(dir)) {
    if (existsSync(join(dir, 'templates', 'common'))) return dir
    if (dirname(dir) === dir) throw new Error(`gpu-engine: no templates folder above ${import.meta.dirname}`)
  }
}

async function filesUnder(root: string): Promise<string[]> {
  const entries = await readdir(root, { withFileTypes: true, recursive: true })
  return entries
    .filter((entry) => entry.isFile())
    .map((entry) => relative(root, join(entry.parentPath, entry.name)).split(sep).join('/'))
    .toSorted()
}

function outputPath(template: string, name: string): string {
  const [first = '', ...rest] = template.split('/')
  return [renamed.get(first) ?? first, ...rest].join('/').replaceAll(NAME, name)
}

interface EngineManifest {
  readonly version: string
  /** True while gpu-engine is not on npm (`"private": true` in its package.json). */
  readonly unpublished: boolean
}

async function engineManifest(root: string = packageRoot()): Promise<EngineManifest> {
  const manifest: unknown = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'))
  if (typeof manifest !== 'object' || manifest === null) return { version: '0.0.0', unpublished: true }
  const version = 'version' in manifest ? String(manifest.version) : '0.0.0'
  return { version, unpublished: 'private' in manifest && manifest.private === true }
}

/** The installed gpu-engine version, from its package.json. `gpu-engine --version` prints it. */
export async function engineVersion(): Promise<string> {
  return (await engineManifest()).version
}

async function versionRange(root: string): Promise<string> {
  return `^${(await engineManifest(root)).version}`
}

/**
 * Every file of a new package as `[relative path, contents]`: the common files, the head's starter and the skill,
 * with the model name and the gpu-engine version filled in. Sorted by path.
 */
export async function renderPackage(name: string, head: HeadKind): Promise<[string, string][]> {
  if (!MODEL_NAME_PATTERN.test(name)) {
    throw engineError('NEW_NAME_INVALID', `\`${name}\` is not a lowercase name of letters, digits and \`-\``)
  }
  const root = packageRoot()
  const version = await versionRange(root)
  const files = new Map<string, string>()
  for (const folder of ['common', head]) {
    const base = join(root, 'templates', folder)
    for (const template of await filesUnder(base)) {
      const text = await readFile(join(base, template), 'utf8')
      files.set(outputPath(template, name), text.replaceAll(NAME, name).replaceAll(VERSION, version))
    }
  }
  files.set(SKILL, await readFile(join(root, SKILL), 'utf8'))
  return [...files].toSorted(([a], [b]) => a.localeCompare(b))
}

/** Writes a new package into `target`, which must be missing or empty. Never overwrites a file. */
export async function scaffold(target: string, name: string, head: HeadKind): Promise<string[]> {
  const files = await renderPackage(name, head)
  if (existsSync(target) && (await readdir(target)).length > 0) {
    throw engineError('NEW_TARGET_EXISTS', `${target} already holds files`)
  }
  for (const [path, text] of files) {
    const file = join(target, path)
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, text, { flag: 'wx' })
  }
  return files.map(([path]) => path)
}

function isHeadKind(value: unknown): value is HeadKind {
  return headKinds.some((kind) => kind === value)
}

/** Scaffolds a new model package in `<--dir or the working directory>/<name>`. */
export async function runNew(ctx: CommandContext): Promise<number> {
  const [name = ''] = ctx.positionals
  const head = ctx.flags.head
  if (!isHeadKind(head)) throw engineError('CLI_FLAG_INVALID', `--head must be one of ${headKinds.join(', ')}`)
  const target = resolve(ctx.dir, name)
  const written = await scaffold(target, name, head)
  const { version, unpublished } = await engineManifest()
  ctx.print(`created ${target} with a ${head} head (${written.length} files)`)
  ctx.print('next:')
  ctx.print(`  cd ${target}`)
  if (unpublished) {
    // A plain `npm install` would fetch the registry's placeholder under this name, not this build.
    ctx.print(`  npm install --save-dev <path>/gpu-engine-${version}.tgz`)
    ctx.print(
      `    (gpu-engine ${version} is not on npm yet: run \`npm pack\` in a gpu-engine checkout to write that file)`,
    )
  } else {
    ctx.print('  npm install')
  }
  ctx.print('  npx gpu-engine doctor')
  ctx.print('  npx gpu-engine loop --log "starter"   (the first loop writes data/train, data/dev and data/test)')
  return 0
}
