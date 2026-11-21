// Ship checks: what `npm pack` would ship, with the weights, against the eval's `ship` options and the zero-dependency
// rule. Owner: S1. SPEC.md section 6 (Ship).

import { execFile } from 'node:child_process'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { diagnostic } from '../errors.ts'
import type { Diagnostic, Project } from '../types.ts'
import { brotliSize } from './gate.ts'
import { weightsPath } from './report.ts'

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

/** A static `import ... from 'x'`, `import 'x'`, `export ... from 'x'` or a dynamic `import('x')` in a shipped file. */
const IMPORT =
  /^[ \t]*import\s*['"]([^'"\n]+)['"]|^[ \t]*(?:import|export)\b[^'"`;=(]*?\bfrom\s*['"]([^'"\n]+)['"]|\bimport\(\s*['"`]([^'"`\n]+)['"`]/gmu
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
  const found: Diagnostic[] = []
  for (const match of text.matchAll(IMPORT)) {
    const line = text.slice(0, match.index).split('\n').length
    const specifier = match[1] ?? match[2] ?? match[3] ?? ''
    found.push(
      diagnostic('SHIP_DEPENDENCY_FOUND', `${file} imports \`${specifier}\`; the shipped module must import nothing`, {
        file,
        line,
      }),
    )
  }
  return found
}

function invalid(message: string): Diagnostic[] {
  return [diagnostic('SHIP_PACKAGE_INVALID', message, { file: PACKAGE_FILE })]
}

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? '' : 's'}`
}

/**
 * Runs the ship checks on a built model package (SPEC.md section 6, Ship): package.json declares no runtime dependency
 * and no shipped script imports anything (`SHIP_DEPENDENCY_FOUND`), `npm pack` ships only `package.json` and the paths
 * in `ship.files` (`SHIP_FILE_NOT_ALLOWED`), the build holds the promoted weights (`SHIP_BUILD_STALE`), and the packed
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
    const base64 = Buffer.from(weights).toString('base64')
    const holds = [...contents.values()].some((bytes) => Buffer.from(bytes).includes(base64))
    if (!holds) {
      findings.push(
        diagnostic(
          'SHIP_BUILD_STALE',
          `no packed file holds ${promoted} as base64, so the size check would measure a build without the promoted weights`,
        ),
      )
    }
  }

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
