// Ship checks: what `npm pack` would ship, with the weights, against the eval's `ship` options and the zero-dependency
// rule. Owner: S1. SPEC.md section 6 (Ship).

import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { diagnostic } from '../errors.ts'
import type { Diagnostic, Project } from '../types.ts'
import { tableRowText } from './build.ts'
import { parseTable } from './dataset.ts'
import { brotliSize } from './gate.ts'
import { readDataBytes } from './io.ts'
import { moduleImports } from './module-imports.ts'
import { parseReport, REPORT_FILE, weightsPath } from './report.ts'

const run = promisify(execFile)

const PACKAGE_FILE = 'package.json'

/** package.json fields that make an installer fetch another package at run time. */
const DEPENDENCY_FIELDS = [
  'dependencies',
  'peerDependencies',
  'optionalDependencies',
  'bundleDependencies',
  'bundledDependencies',
] as const

const SCRIPT = /\.[cm]?js$/u

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function errorText(error: unknown): string {
  if (isRecord(error) && typeof error.stderr === 'string' && error.stderr.trim() !== '') {
    return error.stderr.trim().split('\n')[0] ?? ''
  }
  return error instanceof Error ? error.message : String(error)
}

/** The paths `npm pack --dry-run --json` lists, or why it could not list them. */
async function packedFiles(dir: string): Promise<string[] | string> {
  let stdout: string
  try {
    ;({ stdout } = await run('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], {
      cwd: dir,
      maxBuffer: 16 * 1024 * 1024,
      // On Windows `npm` is the batch file `npm.cmd`, which only a shell runs. The arguments are constant.
      shell: process.platform === 'win32',
    }))
  } catch (error) {
    return `\`npm pack --dry-run\` failed: ${errorText(error)}`
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(stdout)
  } catch {
    return '`npm pack --dry-run --json` did not print JSON'
  }
  const entry: unknown = Array.isArray(parsed) ? parsed[0] : undefined
  if (!isRecord(entry) || !Array.isArray(entry.files)) return '`npm pack --dry-run --json` printed no file list'
  return entry.files.flatMap((file: unknown) => (isRecord(file) && typeof file.path === 'string' ? [file.path] : []))
}

function dependencyFindings(manifest: Record<string, unknown>): Diagnostic[] {
  return DEPENDENCY_FIELDS.filter((field) => field in manifest).map((field) => {
    const value = manifest[field]
    const count = isRecord(value) ? Object.keys(value).length : Array.isArray(value) ? value.length : 0
    return diagnostic('SHIP_DEPENDENCY_FOUND', `package.json has a \`${field}\` field (${count} entries)`, {
      file: PACKAGE_FILE,
    })
  })
}

function importFindings(file: string, text: string): Diagnostic[] {
  return moduleImports(text).map(({ specifier, line }) =>
    diagnostic('SHIP_DEPENDENCY_FOUND', `${file} imports \`${specifier}\`; the shipped module must import nothing`, {
      file,
      line,
    }),
  )
}

function invalid(message: string): Diagnostic[] {
  return [diagnostic('SHIP_PACKAGE_INVALID', message, { file: PACKAGE_FILE })]
}

/** The table `report.json` records, as `[path, sha256]`, or `undefined` without a report or a table in it. */
async function reportedTable(dir: string): Promise<readonly [string, string] | undefined> {
  let text: string
  try {
    text = await readFile(join(dir, REPORT_FILE), 'utf8')
  } catch {
    return undefined
  }
  let entries: [string, { readonly sha256: string }][]
  try {
    entries = Object.entries(parseReport(text).data.table ?? {})
  } catch {
    // doctor's report check reports a report that does not parse.
    return undefined
  }
  const [entry] = entries
  return entry === undefined ? undefined : [entry[0], entry[1].sha256]
}

/**
 * A retrieve head ships the table the harness evaluated: when `report.json` records a table, that file still has the
 * recorded hash, and a packed file holds every row of the table as `gpu-engine build` writes it (`SHIP_BUILD_STALE`).
 */
async function tableFindings(project: Project, packed: readonly string[]): Promise<Diagnostic[]> {
  if (project.model.head.kind !== 'retrieve') return []
  const reported = await reportedTable(project.dir)
  const file = reported?.[0] ?? project.evaluation.table
  if (file === undefined) return []
  let bytes: Uint8Array
  try {
    bytes = await readDataBytes(project, file)
  } catch {
    // The data step reports a missing table.
    return []
  }
  const findings: Diagnostic[] = []
  if (reported !== undefined && createHash('sha256').update(bytes).digest('hex') !== reported[1]) {
    findings.push(
      diagnostic('SHIP_BUILD_STALE', `${file} no longer has the SHA-256 that report.json records for the table`, {
        file,
      }),
    )
  }
  const { rows } = parseTable(new TextDecoder().decode(bytes))
  const missing = rows.filter((row) => !packed.some((text) => text.includes(tableRowText(row))))
  if (missing.length > 0) {
    findings.push(
      diagnostic(
        'SHIP_BUILD_STALE',
        `no packed file holds ${plural(missing.length, 'row')} of ${file}, so the build ships another table than the one evaluated`,
        { file },
      ),
    )
  }
  return findings
}

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? '' : 's'}`
}

/**
 * Runs the ship checks on a built model package (SPEC.md section 6, Ship): package.json declares no runtime dependency
 * and no shipped script imports anything (`SHIP_DEPENDENCY_FOUND`), `npm pack` ships only `package.json` and the paths
 * in `ship.files` (`SHIP_FILE_NOT_ALLOWED`), the build holds the promoted weights and a retrieve head's evaluated table
 * (`SHIP_BUILD_STALE`), and the packed
 * files are within `ship.brotliBytes` after Brotli (`SHIP_SIZE_EXCEEDED`). `SHIP_PACKAGE_INVALID` when package.json or
 * `npm pack` cannot say what ships. Never writes a file.
 */
export async function checkShip(project: Project): Promise<Diagnostic[]> {
  let manifest: unknown
  try {
    manifest = JSON.parse(await readFile(join(project.dir, PACKAGE_FILE), 'utf8'))
  } catch (error) {
    return invalid(
      isRecord(error) && error.code === 'ENOENT' ? 'package.json is missing' : 'package.json does not parse as JSON',
    )
  }
  if (!isRecord(manifest)) return invalid('package.json is not a JSON object')

  const findings = dependencyFindings(manifest)
  const files = await packedFiles(project.dir)
  if (typeof files === 'string') return [...findings, ...invalid(files)]

  const shipped = files.filter((file) => file !== PACKAGE_FILE)
  const contents = new Map<string, Uint8Array>()
  for (const file of shipped) contents.set(file, await readFile(join(project.dir, file)))

  for (const [file, bytes] of contents) {
    if (SCRIPT.test(file)) findings.push(...importFindings(file, new TextDecoder().decode(bytes)))
  }

  const promoted = weightsPath(project.model.name)
  let weights: Uint8Array | undefined
  try {
    weights = await readFile(join(project.dir, promoted))
  } catch (error) {
    if (!(isRecord(error) && error.code === 'ENOENT')) throw error
  }
  if (weights !== undefined) {
    const hex = Buffer.from(weights).toString('hex')
    const holds = [...contents.values()].some((bytes) => Buffer.from(bytes).includes(hex))
    if (!holds) {
      findings.push(
        diagnostic(
          'SHIP_BUILD_STALE',
          `no packed file holds ${promoted} as lowercase hex, so the size check would measure a build without the promoted weights`,
        ),
      )
    }
  }

  const scripts = [...contents].flatMap(([file, bytes]) => (SCRIPT.test(file) ? [new TextDecoder().decode(bytes)] : []))
  findings.push(...(await tableFindings(project, scripts)))

  const ship = project.evaluation.ship
  if (ship === undefined) return findings

  const allowed = new Set(ship.files)
  for (const file of shipped) {
    if (!allowed.has(file)) {
      findings.push(
        diagnostic('SHIP_FILE_NOT_ALLOWED', `npm pack ships ${file}, which ship.files does not list`, { file }),
      )
    }
  }

  let bytes = 0
  for (const content of contents.values()) bytes += brotliSize(content)
  if (bytes > ship.brotliBytes) {
    findings.push(
      diagnostic(
        'SHIP_SIZE_EXCEEDED',
        `${plural(contents.size, 'packed file')}: ${bytes} Brotli bytes, over ship.brotliBytes ${ship.brotliBytes}`,
      ),
    )
  }
  return findings
}
