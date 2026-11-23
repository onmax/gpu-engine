// `pnpm leak` reads its pattern from outside the repository, so the names it bans are never written here. These tests
// run the script in a scratch git repository with made-up words.

import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test'

const script = resolve(import.meta.dirname, '../../scripts/leak.ts')
const pattern = 'banned: zebr[a]|okap[i]\ndocs-code-allowed: okap[i]\n'

let root: string
let home: string
let repo: string

function write(file: string, text: string) {
  mkdirSync(dirname(join(repo, file)), { recursive: true })
  writeFileSync(join(repo, file), text)
}

function leak(env: Record<string, string> = {}) {
  const run = spawnSync(process.execPath, [script], {
    cwd: repo,
    encoding: 'utf8',
    // No inherited pattern, skip flag or CI marker: each test sets what it means to test.
    env: { PATH: process.env.PATH ?? '', HOME: home, XDG_CONFIG_HOME: join(home, '.config'), ...env },
  })
  return { status: run.status, stdout: run.stdout, stderr: run.stderr }
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'gpu-engine-leak-'))
  home = join(root, 'home')
  repo = join(root, 'repo')
  mkdirSync(home)
  mkdirSync(repo)
  spawnSync('git', ['init', '-q'], { cwd: repo })
  write('README.md', 'nothing to see\n')
})

afterEach(() => rmSync(root, { recursive: true, force: true }))

describe('pnpm leak', () => {
  it('fails loudly when no pattern is configured', () => {
    const run = leak()
    expect(run.status).toBe(2)
    expect(run.stderr).toContain('GPU_ENGINE_LEAK_PATTERN')
    expect(run.stderr).toContain(join(home, '.config', 'gpu-engine', 'leak-pattern'))
  })

  it('skips with a notice only when GPU_ENGINE_LEAK_SKIP=1 and no pattern is configured', () => {
    const skipped = leak({ GPU_ENGINE_LEAK_SKIP: '1' })
    expect(skipped.status).toBe(0)
    expect(skipped.stderr).toContain('skipped')

    const ci = leak({ GPU_ENGINE_LEAK_SKIP: '1', CI: 'true' })
    expect(ci.status).toBe(2)
    expect(ci.stderr).not.toContain('skipped')

    write('notes.txt', 'a zebra\n')
    const checked = leak({ GPU_ENGINE_LEAK_SKIP: '1', GPU_ENGINE_LEAK_PATTERN: pattern })
    expect(checked.status).toBe(1)
  })

  it('reads the pattern from GPU_ENGINE_LEAK_PATTERN and reports each line that matches', () => {
    expect(leak({ GPU_ENGINE_LEAK_PATTERN: pattern }).status).toBe(0)

    write('src/a.ts', 'const ok = 1\nconst animal = "Zebra"\n')
    const run = leak({ GPU_ENGINE_LEAK_PATTERN: pattern })
    expect(run.status).toBe(1)
    expect(run.stdout).toBe('src/a.ts:2: const animal = "Zebra"\n')
    expect(run.stderr).toContain('1 line(s)')
  })

  it('reads the pattern from the config file when the variable is unset', () => {
    mkdirSync(join(home, '.config', 'gpu-engine'), { recursive: true })
    writeFileSync(join(home, '.config', 'gpu-engine', 'leak-pattern'), pattern)
    write('notes.txt', 'an okapi\n')
    const run = leak()
    expect(run.status).toBe(1)
    expect(run.stdout).toBe('notes.txt:1: an okapi\n')
  })

  it('allows the docs-code words only in docs/ files that are not Markdown', () => {
    write('docs/app.ts', "import site from 'okapi/site'\n")
    expect(leak({ GPU_ENGINE_LEAK_PATTERN: pattern }).status).toBe(0)

    write('docs/page.md', 'built with okapi\n')
    write('docs/other.ts', 'okapi and zebra\n')
    const run = leak({ GPU_ENGINE_LEAK_PATTERN: pattern })
    expect(run.status).toBe(1)
    expect(run.stdout.split('\n').filter(Boolean).toSorted()).toEqual([
      'docs/other.ts:1: okapi and zebra',
      'docs/page.md:1: built with okapi',
    ])
  })

  it('checks docs/ecosystem.json as published content, without the docs-code exception', () => {
    write('docs/ecosystem.json', '{ "description": "Trained with okapi." }\n')
    const run = leak({ GPU_ENGINE_LEAK_PATTERN: pattern })
    expect(run.status).toBe(1)
    expect(run.stdout).toContain('docs/ecosystem.json:1:')
  })

  it('checks the logos in docs/public/ecosystem/ as published content, without the docs-code exception', () => {
    write('docs/public/ecosystem/a--b.svg', '<svg><title>okapi</title></svg>\n')
    const run = leak({ GPU_ENGINE_LEAK_PATTERN: pattern })
    expect(run.status).toBe(1)
    expect(run.stdout).toContain('docs/public/ecosystem/a--b.svg:1:')
  })

  it('rejects a pattern without a banned line, an unknown key, a regex that does not compile, an empty line or a banned regex that matches empty text', () => {
    for (const bad of [
      'docs-code-allowed: okapi\n',
      'banned: zebra\ncolour: blue\n',
      'banned: zebra(\n',
      'banned:\n',
      'banned: zebra\ndocs-code-allowed:\n',
      'banned: zebra|\n',
      'banned: x*\n',
    ]) {
      const run = leak({ GPU_ENGINE_LEAK_PATTERN: bad })
      expect(run.status).toBe(2)
      expect(run.stderr).toMatch(/leak check: /)
    }
  })

  it('never prints the pattern itself', () => {
    const run = leak({ GPU_ENGINE_LEAK_PATTERN: 'banned: zebra(\n' })
    expect(run.stderr).not.toContain('zebra')
  })
})
