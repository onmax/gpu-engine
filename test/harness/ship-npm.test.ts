// How the ship checks start npm (SPEC.md section 6, Ship): through the shell on Windows, where `npm` is `npm.cmd`.

import { cp, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { loadProject } from '../../src/harness/project.ts'
import { checkShip } from '../../src/harness/ship.ts'

const { calls } = vi.hoisted(() => ({ calls: [] as { file: unknown; options: unknown }[] }))

vi.mock('node:child_process', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:child_process')>()
  return { ...actual, execFile: fakeExecFile }
})

/** Records how npm was started and answers with a pack listing of `package.json` only. */
function fakeExecFile(
  file: unknown,
  _args: unknown,
  options: unknown,
  callback: (error: null, result: { stdout: string; stderr: string }) => void,
): void {
  calls.push({ file, options })
  callback(null, { stdout: JSON.stringify([{ files: [{ path: 'package.json' }] }]), stderr: '' })
}

const fixture = join(import.meta.dirname, '../fixtures/project-tag')
const platform = process.platform
const temps: string[] = []

afterAll(async () => {
  await Promise.all(temps.splice(0).map((dir) => rm(dir, { recursive: true, force: true })))
})

afterEach(() => {
  Object.defineProperty(process, 'platform', { value: platform })
  calls.length = 0
})

describe('checkShip on each platform', () => {
  it.each([
    ['win32', true],
    ['linux', false],
    ['darwin', false],
  ])('on %s runs npm with shell %s', async (name, shell) => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-ship-npm-'))
    temps.push(dir)
    await cp(fixture, dir, { recursive: true })
    await writeFile(join(dir, 'package.json'), JSON.stringify({ name: 'project-tag', version: '0.0.0', private: true }))
    const project = await loadProject(dir)
    Object.defineProperty(process, 'platform', { value: name })
    await checkShip(project)
    expect(calls).toEqual([{ file: 'npm', options: expect.objectContaining({ shell }) }])
  })
})
