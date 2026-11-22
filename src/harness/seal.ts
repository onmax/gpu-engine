// Level 3: `promote --seal` encrypts the test set so only CI can read it, and the checks that hold it there. Owner: H5.
// SPEC.md section 7 (Level 3) and section 8. The guard (sealed.ts) opens, encrypts, decrypts and deletes test files;
// this module decides when, writes the key outside the working tree, the lock, gate.json and the promote workflow.

import { execFile } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { mkdir, readFile, realpath, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { promisify } from 'node:util'
import { diagnostic, engineError, formatDiagnostic } from '../errors.ts'
import type { CommandContext, Diagnostic, Project, SealLevel } from '../types.ts'
import { LOCK_FILE, lockText, parseLock, runDataStep, setPattern } from './dataset.ts'
import type { DataLock, LockedFile } from './dataset.ts'
import { GATE_FILE, gateText, readGateFile } from './gate.ts'
import { readDataFile, writeDataFile } from './io.ts'
import { SCAN_REPAIRED, WORKFLOW_PATHS } from './outputs.ts'
import { KEY_BYTES, listTestFiles, removePlaintext, SEALED_SUFFIX, sealTestFiles } from './sealed.ts'

/** The workflow `promote --seal` writes, relative to the package. */
export const PROMOTE_WORKFLOW = '.github/workflows/promote.yml'

/** The environment variable, and the CI secret, that holds the key. */
export const KEY_VARIABLE = 'GPU_ENGINE_TEST_KEY'

const run = promisify(execFile)

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

async function exists(path: string): Promise<boolean> {
  try {
    await readFile(path)
    return true
  } catch (error) {
    if (isMissingFile(error)) return false
    throw error
  }
}

/** The real path of `path`: symbolic links in its deepest existing ancestor resolved, the rest appended. */
async function canonical(path: string): Promise<string> {
  let existing = path
  const rest: string[] = []
  for (;;) {
    try {
      return join(await realpath(existing), ...rest)
    } catch {
      const parent = dirname(existing)
      if (parent === existing) return path
      rest.unshift(basename(existing))
      existing = parent
    }
  }
}

function isInside(child: string, parent: string): boolean {
  const rel = relative(parent, child)
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel))
}

/** The git working tree that holds `dir`, or `undefined` outside one. */
async function workingTree(dir: string): Promise<string | undefined> {
  try {
    const { stdout } = await run('git', ['rev-parse', '--show-toplevel'], { cwd: dir })
    return stdout.trim()
  } catch {
    return undefined
  }
}

/** Parses a key: 64 hex characters, surrounding whitespace ignored. Throws `SEAL_KEY_INVALID` without echoing it. */
export function parseKey(text: string): Uint8Array {
  const hex = text.trim()
  if (!new RegExp(`^[0-9a-fA-F]{${KEY_BYTES * 2}}$`, 'u').test(hex)) {
    throw engineError('SEAL_KEY_INVALID', `${KEY_VARIABLE} is not ${KEY_BYTES * 2} hex characters`)
  }
  return Buffer.from(hex, 'hex')
}

/**
 * The key `promote` decrypts a sealed test set with. `PROMOTE_OUTSIDE_CI` unless `CI` is `true`, then
 * `SEAL_KEY_MISSING` unless `GPU_ENGINE_TEST_KEY` is set, then `SEAL_KEY_INVALID` when it is not 64 hex characters.
 */
export function sealKey(env: Readonly<Record<string, string | undefined>>): Uint8Array {
  if (env.CI !== 'true') {
    throw engineError('PROMOTE_OUTSIDE_CI', 'the test set is sealed at level 3 and CI is not `true`; nothing was read')
  }
  const text = env[KEY_VARIABLE]
  if (text === undefined || text.trim() === '') {
    throw engineError('SEAL_KEY_MISSING', `the test set is sealed at level 3 and ${KEY_VARIABLE} is not set`)
  }
  return parseKey(text)
}

/** Whether the package's test set is sealed: `gate.json` at level 3, or a sealed file in the test folder. */
export async function isSealed(project: Project, level: SealLevel): Promise<boolean> {
  return level === 3 || (await listTestFiles(project, setPattern(project, 'test'))).sealed.length > 0
}

/**
 * A report written before the seal names the plaintext test files. Its level is below 3 while `gate.json` is at 3,
 * and nothing else may differ.
 */
export function levelAgrees(gate: SealLevel, report: SealLevel): boolean {
  return gate === report || (gate === 3 && report < 3)
}

/**
 * The lock as a report written before the seal recorded it: each sealed test file under its plaintext path, with the
 * plaintext SHA-256. A lock without sealed files is returned as it is.
 */
export function lockBeforeSeal(lock: DataLock): DataLock {
  const entry = lock.test
  if (entry === undefined) return lock
  const files: Record<string, LockedFile> = {}
  for (const [file, locked] of Object.entries(entry.files)) {
    if (file.endsWith(SEALED_SUFFIX) && locked.plaintext !== undefined) {
      files[file.slice(0, -SEALED_SUFFIX.length)] = { sha256: locked.plaintext, examples: locked.examples }
    } else files[file] = locked
  }
  return { ...lock, test: { ...entry, files } }
}

/** `.github/workflows/promote.yml`: the one place the sealed test set is read (SPEC.md section 7, Level 3). */
export function promoteWorkflow(): string {
  return `# Written by \`gpu-engine promote --seal\`. The test set is sealed (level 3): only this workflow reads it, with the
# key in the repository secret ${KEY_VARIABLE}. CI has no candidate (.gpu-engine/ is not committed), so it trains one
# with \`loop\` first, promotes it, and commits the promotion and the read log back to the branch.
name: promote

on:
  workflow_dispatch:

permissions:
  contents: write

concurrency:
  group: promote-\${{ github.ref }}
  cancel-in-progress: false

jobs:
  promote:
    runs-on: ubuntu-latest
    timeout-minutes: 60
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - uses: actions/setup-node@949feb2413d6458794dcd2491c4babbbce0c15c1 # v7.1.0
        with:
          node-version: 24
      - name: Install
        run: |
          set -euo pipefail
          corepack enable
          if [ -f pnpm-lock.yaml ]; then pnpm install --frozen-lockfile
          elif [ -f package-lock.json ]; then npm ci
          else npm install
          fi
      - name: Train a candidate
        run: |
          set -euo pipefail
          ./node_modules/.bin/gpu-engine loop --log "promote workflow"
      - name: Promote
        id: promote
        env:
          ${KEY_VARIABLE}: \${{ secrets.${KEY_VARIABLE} }}
        run: |
          set -euo pipefail
          ./node_modules/.bin/gpu-engine promote
      # Runs after a failed promote too, so every read of the test set stays counted in reads.jsonl. The scan first
      # removes any test input the package's code wrote into these files, or puts them back when it cannot scan.
      # Only exit 0 (clean) and ${SCAN_REPAIRED} (repaired) confirm they are safe to commit: any other code, a refusal
      # or a crash, commits nothing. The job then fails with the scan's exit code.
      - name: Scan and commit the promotion and the read log
        if: \${{ !cancelled() && steps.promote.outcome != 'skipped' }}
        env:
          ${KEY_VARIABLE}: \${{ secrets.${KEY_VARIABLE} }}
        run: |
          set -euo pipefail
          scan=0
          ./node_modules/.bin/gpu-engine promote --scan || scan=$?
          if [ "$scan" -ne 0 ] && [ "$scan" -ne ${SCAN_REPAIRED} ]; then exit "$scan"; fi
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          for path in ${WORKFLOW_PATHS.join(' ')}; do
            if [ -e "$path" ]; then git add -- "$path"; fi
          done
          if git diff --cached --quiet; then exit "$scan"; fi
          git commit -m "chore: promote in CI (\${{ steps.promote.outcome }})"
          git push
          exit "$scan"
`
}

/** What git history holds in plaintext under the test folder. */
interface PlaintextHistory {
  /** Every path but a sealed one, relative to the package, renamed and deleted files included. */
  readonly paths: readonly string[]
  /** Commits on any ref that touch one of them. */
  readonly commits: number
}

/**
 * The plaintext paths under `folder` (relative to the package) in the history of any ref, merged side branches included
 * (`--full-history`: the default simplification skips a branch whose merge leaves the folder unchanged); none outside
 * git.
 */
async function plaintextHistory(dir: string, folder: string): Promise<PlaintextHistory> {
  let stdout: string
  try {
    const args = [
      'log',
      '--all',
      '--full-history',
      '--no-renames',
      '--relative',
      '--name-only',
      '--format=%x00%H',
      '--',
      folder,
    ]
    stdout = (await run('git', ['-c', 'core.quotePath=false', ...args], { cwd: dir, maxBuffer: 64 * 1024 * 1024 }))
      .stdout
  } catch {
    return { paths: [], commits: 0 }
  }
  const paths = new Set<string>()
  let commits = 0
  for (const entry of stdout.split('\0').slice(1)) {
    const names = entry
      .split('\n')
      .slice(1)
      .filter((name) => name.trim() !== '' && !name.endsWith(SEALED_SUFFIX))
    if (names.length === 0) continue
    commits++
    for (const name of names) paths.add(name)
  }
  return { paths: [...paths].toSorted(), commits }
}

/** Where the key goes: `--key-out` resolved against the package, or `~/.gpu-engine/keys/<model name>.key`. */
function keyPath(ctx: CommandContext, project: Project): string {
  const flag = ctx.flags['key-out']
  return typeof flag === 'string'
    ? resolve(project.dir, flag)
    : join(homedir(), '.gpu-engine', 'keys', `${project.model.name}.key`)
}

/** Why the eval file's test generator breaks level 3, or `undefined` when it declares none. */
function testGenerator(project: Project): string | undefined {
  const { generate, seed } = project.evaluation.data
  if (generate?.test === undefined) return undefined
  return `${basename(project.evalFile)} declares generate.test; with it and seed ${seed} anyone can rebuild the sealed rows without the key`
}

/** Why `promote --seal` must not run, or `undefined`. Checks everything before anything is written. */
async function refusal(project: Project, key: string): Promise<string | undefined> {
  const gate = await readGateFile(project)
  if (gate.level === 3) return `${GATE_FILE} is already at level 3; the test set is sealed`
  const { sealed } = await listTestFiles(project, setPattern(project, 'test'))
  if (sealed.length > 0) return `${sealed.join(', ')} already ${sealed.length === 1 ? 'exists' : 'exist'}`
  if (await exists(join(project.dir, PROMOTE_WORKFLOW))) return `${PROMOTE_WORKFLOW} already exists`
  const target = await canonical(key)
  const roots = [project.dir, await workingTree(project.dir)].filter((root) => root !== undefined)
  for (const root of roots) {
    if (isInside(target, await canonical(root))) return `the key path ${key} is inside ${root}; keep the key outside`
  }
  if (await exists(key)) return `the key path ${key} already exists; pass --key-out with a new file`
  return undefined
}

/**
 * `gpu-engine promote --seal`: the data step, then the key outside the working tree, the sealed copies, the lock,
 * `gate.json` at level 3 and the promote workflow, and last the plaintext test files deleted. Prints no key.
 */
export async function sealTestSet(ctx: CommandContext, project: Project): Promise<number> {
  const generator = testGenerator(project)
  if (generator !== undefined) throw engineError('SEAL_GENERATOR_FOUND', `${generator}; nothing was sealed`)
  const key = keyPath(ctx, project)
  const refused = await refusal(project, key)
  if (refused !== undefined) throw engineError('SEAL_REFUSED', `${refused}; nothing was sealed`)

  const step = await runDataStep(ctx, project)
  for (const entry of step.diagnostics) ctx.printError(formatDiagnostic(entry))
  if (step.diagnostics.length > 0) return 1
  const entry = step.lock.test
  if (entry === undefined || Object.keys(entry.files).length === 0) {
    throw engineError('SEAL_REFUSED', `${LOCK_FILE} records no test file to seal; nothing was sealed`)
  }

  const secret = randomBytes(KEY_BYTES)
  await mkdir(dirname(key), { recursive: true, mode: 0o700 })
  await writeFile(key, `${secret.toString('hex')}\n`, { flag: 'wx', mode: 0o600 })

  const sealed = await sealTestFiles(ctx, project, secret, entry.files)
  const lock: DataLock = { ...step.lock, test: { ...entry, files: sealed } }
  await writeDataFile(project, LOCK_FILE, lockText(lock), 'replace')
  const gate = await readGateFile(project)
  await writeFile(join(project.dir, GATE_FILE), gateText({ level: 3, promoted: gate.promoted }))
  await mkdir(dirname(join(project.dir, PROMOTE_WORKFLOW)), { recursive: true })
  await writeFile(join(project.dir, PROMOTE_WORKFLOW), promoteWorkflow(), { flag: 'wx' })
  const plaintext = Object.keys(entry.files).toSorted()
  await removePlaintext(project, plaintext)

  const history = await plaintextHistory(project.dir, dirname(setPattern(project, 'test')))
  if (history.commits > 0) {
    const count = history.paths.length
    const files = `${count} plaintext test ${count === 1 ? 'file' : 'files'}`
    const commits = `${history.commits} ${history.commits === 1 ? 'commit' : 'commits'}`
    const message = `git history holds ${files} in ${commits}; the seal stands, but a clone still reads those rows`
    ctx.printError(formatDiagnostic(diagnostic('SEAL_HISTORY_PLAINTEXT', message, { file: history.paths[0] })))
  }

  for (const file of plaintext) {
    const rows = entry.files[file]?.examples ?? 0
    ctx.print(
      `sealed: ${file} -> ${file}${SEALED_SUFFIX} (${rows} ${rows === 1 ? 'row' : 'rows'}); the plaintext is deleted`,
    )
  }
  ctx.print(`${LOCK_FILE}: records the sealed files and keeps the fingerprints`)
  ctx.print(`${GATE_FILE}: level 3; promote now runs only in CI with ${KEY_VARIABLE}`)
  ctx.print(`workflow: ${PROMOTE_WORKFLOW}`)
  ctx.print(`key: written to ${key} (mode 0600); it is not printed`)
  ctx.print(
    `next: gh secret set ${KEY_VARIABLE} < ${key}, then delete ${key} from every machine an agent works on and keep a copy where no agent can read it`,
  )
  return 0
}

/**
 * The static level 3 checks `doctor` runs when `gate.json` is at level 3: no plaintext test file, the lock's test
 * entry naming exactly the sealed files, the promote workflow present, and no test generator. Reads and decrypts
 * nothing.
 */
export async function checkSeal(project: Project): Promise<Diagnostic[]> {
  const found: Diagnostic[] = []
  const { plain, sealed } = await listTestFiles(project, setPattern(project, 'test'))
  for (const file of plain) {
    const message = `${file} is a plaintext test file in a package sealed at level 3`
    found.push(diagnostic('SEAL_PLAINTEXT_FOUND', message, { file }))
  }

  let lock: DataLock | undefined
  try {
    lock = parseLock(await readDataFile(project, LOCK_FILE))
  } catch (error) {
    if (!isMissingFile(error)) throw error
  }
  const entry = lock?.test
  if (sealed.length === 0) {
    const message = `${GATE_FILE} is at level 3, but no file matches the sealed test pattern`
    found.push(diagnostic('SEAL_LOCK_INVALID', message, { file: LOCK_FILE }))
  } else if (entry === undefined) {
    const message = `${LOCK_FILE} has no test entry; the sealed files are ${sealed.join(', ')}`
    found.push(diagnostic('SEAL_LOCK_INVALID', message, { file: LOCK_FILE }))
  } else {
    const recorded = Object.keys(entry.files).toSorted()
    const unsealed = recorded.filter(
      (file) => !file.endsWith(SEALED_SUFFIX) || entry.files[file]?.plaintext === undefined,
    )
    const same = recorded.length === sealed.length && recorded.every((file, index) => file === sealed[index])
    if (unsealed.length > 0 || !same) {
      const message = `the test entry of ${LOCK_FILE} names ${recorded.join(', ') || 'no file'}; the sealed files are ${sealed.join(', ')}, each with a plaintext hash`
      found.push(diagnostic('SEAL_LOCK_INVALID', message, { file: LOCK_FILE }))
    }
  }

  let workflow: string | undefined
  try {
    workflow = await readFile(join(project.dir, PROMOTE_WORKFLOW), 'utf8')
  } catch (error) {
    if (!isMissingFile(error)) throw error
  }
  if (workflow === undefined) {
    found.push(diagnostic('SEAL_WORKFLOW_MISSING', `${PROMOTE_WORKFLOW} does not exist`, { file: PROMOTE_WORKFLOW }))
  } else if (
    !workflow.includes(KEY_VARIABLE) ||
    !workflow.includes('gpu-engine promote\n') ||
    !workflow.includes('gpu-engine promote --scan')
  ) {
    const message = `${PROMOTE_WORKFLOW} does not run \`gpu-engine promote\` and \`gpu-engine promote --scan\` with ${KEY_VARIABLE}`
    found.push(diagnostic('SEAL_WORKFLOW_MISSING', message, { file: PROMOTE_WORKFLOW }))
  }

  const generator = testGenerator(project)
  if (generator !== undefined) {
    found.push(diagnostic('SEAL_GENERATOR_FOUND', generator, { file: basename(project.evalFile) }))
  }
  return found
}
