// `pnpm ecosystem [path]`: writes docs/ecosystem.json from projects.json of the private list repository
// onmax/awesome-tiny-webgpu-models, through `gh api`, or from a local copy at `path`. It drops every entry whose record
// names a word that `pnpm leak` bans, checks the shape the Ecosystem page reads, and writes the rest. Never edit
// docs/ecosystem.json by hand (AGENTS.md).
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { banned } from '../../scripts/banned.ts'

export const listRepo = 'onmax/awesome-tiny-webgpu-models'

export const kinds = ['model', 'toolkit', 'integration'] as const
export const categories = ['code', 'language', 'search', 'vision', 'design', 'toolkit'] as const
export const backends = ['webgpu', 'cpu', 'wasm', 'webgl'] as const

export interface ProjectStats {
  stars: number | null
  createdAt: string | null
  pushedAt: string | null
  archived: boolean
  license: string | null
  npmWeeklyDownloads: number | null
}

export interface Project {
  name: string
  repo: string
  kind: (typeof kinds)[number]
  category: (typeof categories)[number]
  description: string
  homepage: string | null
  npm: string | null
  params: number | null
  weightsBytes: number | null
  precision: string | null
  backends: (typeof backends)[number][]
  training: string | null
  integrates: string | null
  sources: Record<string, string>
  added: string
  stats: ProjectStats
}

export interface Ecosystem {
  refreshedAt: string
  projects: Project[]
}

const repoPattern = /^[A-Za-z0-9-]+\/[A-Za-z0-9._-]+$/
const recordKeys = [
  'name',
  'repo',
  'kind',
  'category',
  'description',
  'homepage',
  'npm',
  'params',
  'weightsBytes',
  'precision',
  'backends',
  'training',
  'integrates',
  'sources',
  'added',
  'stats',
]

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)
const isString = (value: unknown): value is string => typeof value === 'string' && value !== ''
const orNull =
  <T>(check: (value: unknown) => value is T) =>
  (value: unknown): value is T | null =>
    value === null || check(value)
const isCount = (value: unknown): value is number => Number.isInteger(value) && (value as number) >= 0
const isDate = (value: unknown): value is string => typeof value === 'string' && !Number.isNaN(Date.parse(value))
const isHttps = (value: unknown): value is string => typeof value === 'string' && /^https:\/\/[^\s]+$/.test(value)
const isOneOf =
  <T extends string>(values: readonly T[]) =>
  (value: unknown): value is T =>
    values.includes(value as T)

/** The problems of one entry of projects.json, as `field: problem` lines. An empty list means the entry is valid. */
export function entryProblems(entry: unknown): string[] {
  if (!isObject(entry)) return ['the entry is not an object']
  const problems: string[] = []
  const keys = Object.keys(entry)
  const missing = recordKeys.filter((key) => !keys.includes(key))
  const extra = keys.filter((key) => !recordKeys.includes(key))
  if (missing.length > 0) problems.push(`missing keys: ${missing.join(', ')}`)
  if (extra.length > 0) problems.push(`unknown keys: ${extra.join(', ')}`)
  const check = (field: string, ok: boolean, expected: string) => {
    if (keys.includes(field) && !ok)
      problems.push(`${field}: expected ${expected}, got ${JSON.stringify(entry[field])}`)
  }
  check('name', isString(entry.name), 'a non-empty string')
  check('repo', typeof entry.repo === 'string' && repoPattern.test(entry.repo), 'owner/name')
  check('kind', isOneOf(kinds)(entry.kind), kinds.join(' | '))
  check('category', isOneOf(categories)(entry.category), categories.join(' | '))
  check('description', isString(entry.description), 'a non-empty string')
  check(
    'homepage',
    entry.homepage === null || (isHttps(entry.homepage) && !/^https:\/\/(www\.)?github\.com\//.test(entry.homepage)),
    'an https URL that is not on github.com, or null',
  )
  check('npm', orNull(isString)(entry.npm), 'an npm package name or null')
  check('params', entry.params === null || (isCount(entry.params) && entry.params > 0), 'a positive integer or null')
  check(
    'weightsBytes',
    entry.weightsBytes === null || (isCount(entry.weightsBytes) && entry.weightsBytes > 0),
    'a positive integer or null',
  )
  check('precision', orNull(isString)(entry.precision), 'a string or null')
  check(
    'backends',
    Array.isArray(entry.backends) &&
      entry.backends.length > 0 &&
      entry.backends.every(isOneOf(backends)) &&
      new Set(entry.backends).size === entry.backends.length,
    `a non-empty list of distinct ${backends.join(' | ')}`,
  )
  check('training', orNull(isString)(entry.training), 'a string or null')
  check(
    'integrates',
    entry.kind === 'integration'
      ? typeof entry.integrates === 'string' && repoPattern.test(entry.integrates)
      : entry.integrates === null,
    entry.kind === 'integration' ? 'owner/name' : 'null',
  )
  check('sources', isObject(entry.sources) && Object.values(entry.sources).every(isHttps), 'an object of https URLs')
  check('added', typeof entry.added === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(entry.added), 'YYYY-MM-DD')
  const stats = entry.stats
  check(
    'stats',
    isObject(stats) &&
      orNull(isCount)(stats.stars) &&
      orNull(isDate)(stats.createdAt) &&
      orNull(isDate)(stats.pushedAt) &&
      typeof stats.archived === 'boolean' &&
      orNull(isString)(stats.license) &&
      orNull(isCount)(stats.npmWeeklyDownloads),
    '{ stars, createdAt, pushedAt, archived, license, npmWeeklyDownloads }',
  )
  return problems
}

/** Checks the whole file and returns it typed, or throws with every problem it found. */
export function parseEcosystem(data: unknown): Ecosystem {
  if (!isObject(data) || !isDate(data.refreshedAt) || !Array.isArray(data.projects))
    throw new Error('projects.json: expected { refreshedAt: <ISO date>, projects: [...] }')
  const problems = data.projects.flatMap((entry, index) =>
    entryProblems(entry).map(
      (problem) => `projects[${index}]${isObject(entry) ? ` (${String(entry.repo)})` : ''}: ${problem}`,
    ),
  )
  const repos = data.projects.map((entry) => (isObject(entry) ? entry.repo : undefined))
  for (const [index, repo] of repos.entries())
    if (repos.indexOf(repo) !== index) problems.push(`projects[${index}]: repo ${String(repo)} is listed twice`)
  if (problems.length > 0) throw new Error(`projects.json has ${problems.length} problem(s):\n${problems.join('\n')}`)
  return { refreshedAt: data.refreshedAt, projects: data.projects as Project[] }
}

/** Splits the entries into those the site keeps and those whose record names a banned word. */
export function dropBanned<T>(projects: T[]): { kept: T[]; dropped: T[] } {
  const kept: T[] = []
  const dropped: T[] = []
  for (const project of projects) (banned.test(JSON.stringify(project)) ? dropped : kept).push(project)
  return { kept, dropped }
}

/** Reads projects.json (a parsed value), drops the banned entries, checks the shape and returns the file to write. */
export function sync(data: unknown): { ecosystem: Ecosystem; dropped: string[] } {
  const raw = isObject(data) && Array.isArray(data.projects) ? data.projects : []
  const { kept, dropped } = dropBanned(raw)
  const ecosystem = parseEcosystem({ ...(isObject(data) ? data : {}), projects: kept })
  return {
    ecosystem,
    dropped: dropped.map((entry) => (isObject(entry) ? String(entry.repo ?? entry.name) : JSON.stringify(entry))),
  }
}

export function serialize(ecosystem: Ecosystem): string {
  return `${JSON.stringify(ecosystem, null, 2)}\n`
}

if (import.meta.main) {
  const path = process.argv[2]
  const text = path
    ? readFileSync(path, 'utf8')
    : execFileSync(
        'gh',
        ['api', `repos/${listRepo}/contents/projects.json`, '-H', 'Accept: application/vnd.github.raw'],
        { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
      )
  const { ecosystem, dropped } = sync(JSON.parse(text))
  // A dropped entry is logged by its slug only, so the banned word itself is not printed.
  for (const repo of dropped) console.log(`ecosystem: dropped ${repo}, its record names a word pnpm leak bans`)
  writeFileSync(fileURLToPath(new URL('../ecosystem.json', import.meta.url)), serialize(ecosystem))
  console.log(
    `ecosystem: wrote ecosystem.json with ${ecosystem.projects.length} project(s) from ${path ?? listRepo}, refreshed ${ecosystem.refreshedAt}`,
  )
}
