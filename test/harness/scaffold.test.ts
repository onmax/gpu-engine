import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vite-plus/test'
import { bundle } from '../../templates/common/scripts/build.ts'
import { main } from '../../src/cli/main.ts'
import { runDataStep } from '../../src/harness/dataset.ts'
import { loadProject } from '../../src/harness/project.ts'
import { renderPackage, scaffold } from '../../src/harness/scaffold.ts'
import type { HeadKind } from '../../src/harness/scaffold.ts'
import type { CommandContext } from '../../src/types.ts'

const repo = join(import.meta.dirname, '../..')
const heads: readonly HeadKind[] = ['tag', 'pooled', 'retrieve']
const rules = [
  'Tune on dev.',
  'Read scores from the promoted report, never from memory.',
  'Make one change per try.',
  'Log every try, kept or dropped.',
  'Never open the test set.',
]
const temps: string[] = []

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-new-'))
  temps.push(dir)
  return dir
}

async function cli(cwd: string, ...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd, print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

function context(dir: string): CommandContext {
  return { command: 'loop', dir, positionals: [], flags: {}, print: () => {}, printError: () => {} }
}

afterEach(async () => {
  for (const dir of temps.splice(0)) await rm(dir, { recursive: true, force: true })
})

describe('gpu-engine new', () => {
  it.each(heads)('writes the package layout for a %s head', async (head) => {
    const files = (await renderPackage('demo', head)).map(([path]) => path)
    expect(files).toEqual(
      expect.arrayContaining([
        'demo.model.ts',
        'demo.eval.ts',
        'src/index.ts',
        'src/decode.ts',
        'src/weights.ts',
        'scripts/build.ts',
        'AGENTS.md',
        'SPEC.md',
        'skills/gpu-engine/SKILL.md',
        '.github/workflows/ci.yml',
        '.gitignore',
        'package.json',
        'tsconfig.json',
      ]),
    )
    expect(files.includes('data/table.jsonl')).toBe(head === 'retrieve')
    expect(files.some((path) => path.startsWith('data/train') || path.startsWith('data/test'))).toBe(false)
  })

  it.each(heads)('fills in the name and the gpu-engine version for a %s head', async (head) => {
    const rendered = await renderPackage('unit-phrases', head)
    for (const [path, text] of rendered) {
      expect(path).not.toContain('NEW_MODEL_NAME')
      expect(text, path).not.toMatch(/NEW_MODEL_NAME|GPU_ENGINE_VERSION/u)
    }
    const files = new Map(rendered)
    const engine: { readonly version: string } = JSON.parse(await readFile(join(repo, 'package.json'), 'utf8'))
    const manifest: unknown = JSON.parse(files.get('package.json') ?? '')
    expect(manifest).toMatchObject({ name: 'unit-phrases', private: true })
    expect(manifest).not.toHaveProperty('dependencies')
    expect(manifest).toHaveProperty('devDependencies', {
      'gpu-engine': `^${engine.version}`,
    })
    expect(files.get('unit-phrases.model.ts')).toContain("name: 'unit-phrases'")
  })

  it('writes the five agent rules into AGENTS.md, pointing at the model SPEC.md', async () => {
    const files = new Map(await renderPackage('demo', 'tag'))
    const agents = files.get('AGENTS.md') ?? ''
    expect(agents).toContain('](./SPEC.md)')
    for (const rule of rules) expect(agents).toContain(`- ${rule}`)
    const skill = await readFile(join(repo, 'skills/gpu-engine/SKILL.md'), 'utf8')
    expect(files.get('skills/gpu-engine/SKILL.md')).toBe(skill)
  })

  it('writes a CI gate that runs doctor and promote --verify under strict shell flags', async () => {
    const workflow = new Map(await renderPackage('demo', 'pooled')).get('.github/workflows/ci.yml') ?? ''
    const script = workflow.slice(workflow.indexOf('set -euo pipefail'))
    expect(script).toMatch(/^set -euo pipefail\n/u)
    expect(script).toContain('gpu-engine doctor')
    expect(script).toContain('gpu-engine promote --verify')
  })

  it.each(heads)(
    'a fresh %s package loads, passes doctor, and its generated sets pass every data check',
    async (head) => {
      const work = await tempDir()
      const created = await cli(work, 'new', 'demo', '--head', head)
      expect(created.err).toBe('')
      expect(created.code).toBe(0)
      const dir = join(work, 'demo')
      const project = await loadProject(dir)
      expect(project.model.name).toBe('demo')
      expect(project.model.head.kind).toBe(head)

      const before = await cli(dir, 'doctor')
      expect(before.err).toBe('')
      expect(before.code).toBe(0)

      const step = await runDataStep(context(dir), project)
      expect(step.diagnostics).toEqual([])
      expect(step.written.toSorted()).toEqual(['data/dev/main.jsonl', 'data/test/main.jsonl', 'data/train/main.jsonl'])
      expect(Object.keys(step.lock).toSorted()).toEqual(
        head === 'retrieve' ? ['dev', 'table', 'test', 'train'] : ['dev', 'test', 'train'],
      )
      const fingerprints = step.lock.test?.fingerprints
      expect(fingerprints?.groups.length).toBeGreaterThan(0)
      expect(fingerprints?.vocabulary.length).toBeGreaterThan(0)

      if (head !== 'retrieve') {
        // The decode and the rule baseline run on every dev example, and the baseline is not perfect.
        const { baselines, decode, metric } = project.evaluation
        const dev = Object.values(step.examples.dev).flat()
        let baseline = 0
        for (const { input, gold } of dev) {
          if (typeof input !== 'string') throw new Error('the starters generate text inputs')
          const reference = decode === undefined ? gold : decode(gold, input)
          for (const rule of Object.values(baselines)) baseline += metric(rule(input), reference)
        }
        expect(dev.length).toBeGreaterThan(0)
        expect(baseline / dev.length).toBeLessThan(1)
      }

      const after = await cli(dir, 'doctor')
      expect(after.err).toBe('')
      expect(after.code).toBe(0)
    },
    30_000,
  )

  it('the same name and head write the same files', async () => {
    expect(await renderPackage('demo', 'retrieve')).toEqual(await renderPackage('demo', 'retrieve'))
  })

  it('refuses a name that is not a lowercase package name with NEW_NAME_INVALID', async () => {
    const work = await tempDir()
    for (const name of ['Demo', '@scope/demo', '../demo', 'demo model', '1demo']) {
      const { code, err } = await cli(work, 'new', name, '--head', 'tag')
      expect(code).toBe(1)
      expect(err).toMatch(/^NEW_NAME_INVALID: /u)
    }
    expect(existsSync(join(work, 'demo'))).toBe(false)
  })

  it('never writes into a folder that holds files: NEW_TARGET_EXISTS', async () => {
    const work = await tempDir()
    await mkdir(join(work, 'demo'))
    await writeFile(join(work, 'demo', 'notes.txt'), 'keep me')
    const { code, err } = await cli(work, 'new', 'demo', '--head', 'tag')
    expect(code).toBe(1)
    expect(err).toMatch(/^NEW_TARGET_EXISTS: /u)
    expect(await readFile(join(work, 'demo', 'notes.txt'), 'utf8')).toBe('keep me')
    expect(existsSync(join(work, 'demo', 'demo.model.ts'))).toBe(false)
  })

  it('prints next steps that work while gpu-engine is unpublished and promises no data folder', async () => {
    const work = await tempDir()
    const engine: { readonly version: string; readonly private?: boolean } = JSON.parse(
      await readFile(join(repo, 'package.json'), 'utf8'),
    )
    const { code, out } = await cli(work, 'new', 'demo', '--head', 'tag')
    expect(code).toBe(0)
    expect(engine.private).toBe(true)
    expect(out).toContain(`npm install --save-dev <path>/gpu-engine-${engine.version}.tgz`)
    expect(out).toContain('`npm pack` in a gpu-engine checkout')
    expect(out).not.toMatch(/^ {2}npm install$/mu)
    expect(out).toContain('npx gpu-engine loop --log "starter"')
    expect(existsSync(join(work, 'demo', 'data', 'train'))).toBe(false)
    const help = await cli(work, '--help')
    expect(help.out).not.toContain('data folders')
  })

  it('writes into an empty folder and into --dir', async () => {
    const work = await tempDir()
    await mkdir(join(work, 'models', 'demo'), { recursive: true })
    const { code } = await cli(work, 'new', 'demo', '--head', 'pooled', '--dir', 'models')
    expect(code).toBe(0)
    expect(existsSync(join(work, 'models', 'demo', 'demo.eval.ts'))).toBe(true)
    expect(await scaffold(join(work, 'other'), 'other', 'tag')).toContain('other.model.ts')
  })
})

describe('the template build (scripts/build.ts)', () => {
  it('bundles the entry, relative modules and an installed package into one module that imports nothing', async () => {
    const dir = await tempDir()
    const engine = join(dir, 'node_modules', 'engine')
    await mkdir(join(engine, 'dist'), { recursive: true })
    await mkdir(join(dir, 'src'))
    await writeFile(
      join(engine, 'package.json'),
      JSON.stringify({
        name: 'engine',
        type: 'module',
        exports: { '.': { types: './x.d.ts', import: './dist/index.mjs' } },
      }),
    )
    await writeFile(join(engine, 'dist', 'index.mjs'), 'import { b as twice } from "./chunk.mjs";\nexport { twice };\n')
    await writeFile(join(engine, 'dist', 'chunk.mjs'), 'const b = (x) => x * 2;\nexport { b };\n')
    await writeFile(join(dir, 'src', 'weights.ts'), "export const weightsHex: string = '0001'\n")
    await writeFile(
      join(dir, 'src', 'index.ts'),
      [
        "import { twice } from 'engine'",
        "import type { Unused } from 'engine'",
        "import { weightsHex } from './weights.ts'",
        'export interface Shape { readonly n: number }',
        'export function run(n: number): number {',
        '  return twice(n) + weightsHex.length',
        '}',
        'export default run',
        'export const result = run(5)',
        '',
      ].join('\n'),
    )
    const text = bundle(join(dir, 'src', 'index.ts'), dir)
    expect(text).not.toMatch(/^\s*import\b/mu)
    await writeFile(join(dir, 'out.mjs'), text)
    const built: Readonly<Record<string, unknown>> = await import(join(dir, 'out.mjs'))
    expect(built.result).toBe(14)
    expect(built.run).toEqual(expect.any(Function))
    expect(built.default).toBe(built.run)
  })

  it('stops on a Node built-in, since the shipped module runs in browsers', async () => {
    const dir = await tempDir()
    await writeFile(join(dir, 'index.ts'), "import { readFileSync } from 'node:fs'\nexport const read = readFileSync\n")
    expect(() => bundle(join(dir, 'index.ts'), dir)).toThrow(/node:fs/u)
  })
})
