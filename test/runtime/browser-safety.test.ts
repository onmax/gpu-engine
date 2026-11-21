// The runtime entry is browser-safe: nothing reachable from `gpu-engine` imports a `node:` module (SPEC.md section 11).
// Checked twice: on the source import graph, and on the chunks a fresh build links from `index.mjs`.

import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, describe, expect, it } from 'vite-plus/test'

const repo = fileURLToPath(new URL('../..', import.meta.url))
const specifiers = /(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+)['"]([^'"]+)['"]/g

/** Every file reachable from `entry` through relative imports, and every non-relative specifier with its importer. */
function importGraph(entry: string): { files: string[]; external: string[] } {
  const seen = new Set<string>()
  const external: string[] = []
  const queue = [entry]
  for (let file = queue.pop(); file !== undefined; file = queue.pop()) {
    if (seen.has(file)) continue
    seen.add(file)
    for (const [, specifier = ''] of readFileSync(file, 'utf8').matchAll(specifiers)) {
      if (specifier.startsWith('.')) queue.push(resolve(dirname(file), specifier))
      else external.push(`${file.slice(repo.length)} imports '${specifier}'`)
    }
  }
  return { files: [...seen], external }
}

const out = mkdtempSync(join(tmpdir(), 'gpu-engine-pack-'))

afterAll(() => {
  rmSync(out, { recursive: true, force: true })
})

describe('browser safety', () => {
  it('src/index.ts reaches only relative imports, so no node: module and no dependency', () => {
    const { files, external } = importGraph(join(repo, 'src/index.ts'))
    expect(files.some((file) => file.endsWith('src/runtime/load.ts'))).toBe(true)
    expect(files.some((file) => file.includes('/harness/') || file.includes('/train/'))).toBe(false)
    expect(external).toEqual([])
  })

  it('no chunk reachable from a fresh dist/index.mjs names a node: module', () => {
    const built = spawnSync(join(repo, 'node_modules/.bin/vp'), ['pack', '--out-dir', out, '--no-dts'], {
      cwd: repo,
      encoding: 'utf8',
    })
    expect(built.status, `${built.stdout}${built.stderr}`).toBe(0)
    const { files, external } = importGraph(join(out, 'index.mjs'))
    expect(files.length).toBeGreaterThan(0)
    expect(external).toEqual([])
    // A `node:` specifier in any quoted string, so `require('node:fs')` counts too.
    for (const file of files) expect(readFileSync(file, 'utf8'), file).not.toMatch(/(['"])node:[^'"]*\1/)
  }, 120_000)
})
