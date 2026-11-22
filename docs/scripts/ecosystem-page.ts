// Writes the Ecosystem page, content/ecosystem.md at /ecosystem, from docs/ecosystem.json, which `pnpm ecosystem`
// syncs from the list repository. The page is gitignored. It links each project to its homepage and its npm page and
// shows the repository slug as text: the site links to no github.com page (AGENTS.md).
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { categories, dropBanned, type Ecosystem, parseEcosystem, type Project } from './ecosystem.ts'

const site = fileURLToPath(new URL('../', import.meta.url))
export const source = 'ecosystem.json'
export const target = 'content/ecosystem.md'

const headings: Record<Project['category'], string> = {
  code: 'Code models',
  language: 'Language models',
  search: 'Search models',
  vision: 'Vision models',
  design: 'Design models',
  toolkit: 'Toolkits',
}
const backendLabels: Record<Project['backends'][number], string> = {
  webgpu: 'WebGPU',
  cpu: 'CPU',
  wasm: 'WASM',
  webgl: 'WebGL',
}

const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`

/** 41000 as `41K`, 1250000 as `1.3M`. */
export function formatCount(value: number): string {
  if (value < 1000) return String(value)
  if (value < 1_000_000) return `${Number((value / 1000).toFixed(value < 10_000 ? 1 : 0))}K`
  return `${Number((value / 1_000_000).toFixed(1))}M`
}

/** 30720 as `30.7 kB`. */
export function formatBytes(value: number): string {
  if (value < 1000) return `${value} B`
  if (value < 1_000_000) return `${Number((value / 1000).toFixed(1))} kB`
  return `${Number((value / 1_000_000).toFixed(1))} MB`
}

const cell = (text: string) => text.replaceAll('|', '\\|').replaceAll('\n', ' ')
const day = (iso: string) => new Date(iso).toISOString().slice(0, 10)

function projectCell(project: Project): string {
  return `**${cell(project.name)}** \`${project.repo}\``
}

function activity(project: Project): string {
  const { stars, pushedAt, archived } = project.stats
  const parts = [
    stars === null ? null : `${formatCount(stars)} ${stars === 1 ? 'star' : 'stars'}`,
    pushedAt ? day(pushedAt) : null,
  ]
  if (archived) parts.push('archived')
  const text = parts.filter((part) => part !== null).join(', ')
  return text || 'n/a'
}

function links(project: Project): string {
  const out: string[] = []
  if (project.homepage) out.push(`[demo](${project.homepage})`)
  if (project.npm) out.push(`[npm](https://www.npmjs.com/package/${project.npm})`)
  return out.join(', ') || 'none'
}

function weights(project: Project): string {
  if (project.weightsBytes === null) return project.precision ?? 'n/a'
  return [formatBytes(project.weightsBytes), project.precision].filter(Boolean).join(' ')
}

function table(header: string[], rows: string[][]): string {
  return [
    `| ${header.join(' | ')} |`,
    `| ${header.map(() => '---').join(' | ')} |`,
    ...rows.map((row) => `| ${row.join(' | ')} |`),
  ].join('\n')
}

const backendList = (project: Project) => project.backends.map((backend) => backendLabels[backend]).join(', ')

function intro(projects: Project[]): string {
  const models = projects.filter((project) => project.kind === 'model').length
  const toolkits = projects.filter((project) => project.kind === 'toolkit').length
  const integrations = projects.filter((project) => project.kind === 'integration').length
  const sizes = projects.flatMap((project) =>
    project.kind === 'model' && project.weightsBytes !== null ? [project.weightsBytes] : [],
  )
  const parts = [
    `${count(models, 'tiny model', 'tiny models')} that ${models === 1 ? 'runs' : 'run'} in the browser on WebGPU or the CPU`,
  ]
  if (toolkits > 0) parts.push(`${count(toolkits, 'toolkit', 'toolkits')} for building them`)
  if (integrations > 0)
    parts.push(
      `${count(integrations, 'integration', 'integrations')} that ${integrations === 1 ? 'ships' : 'ship'} them in apps`,
    )
  const list = parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}`
  const range =
    sizes.length > 0
      ? `, with weights from ${formatBytes(Math.min(...sizes))} to ${formatBytes(Math.max(...sizes))}`
      : ''
  return `${list}${range}.`
}

/** The page's Markdown for an already checked ecosystem.json. */
export function renderEcosystem(ecosystem: Ecosystem): string {
  const projects = dropBanned(ecosystem.projects).kept
  const names = new Map(projects.map((project) => [project.repo, project.name]))
  const frontmatter = [
    '---',
    'title: "Tiny WebGPU models"',
    `description: ${JSON.stringify(
      'Tiny machine learning models that run in the browser on WebGPU or the CPU, with their parameters, weight size, backends, stars and npm packages.',
    )}`,
    'seo.title: "Tiny WebGPU models, toolkits and integrations"',
    'keywords: [tiny models, WebGPU, WebGPU models, in-browser machine learning, on-device ML, int6, WGSL]',
    'icon: i-lucide-boxes',
    '---',
  ]
  const sections: string[] = []
  for (const category of categories) {
    const rows = projects.filter((project) => project.kind !== 'integration' && project.category === category)
    if (rows.length === 0) continue
    sections.push(
      `## ${headings[category]}\n\n${table(
        ['Project', 'What it does', 'Params', 'Weights', 'Backends', 'Stars and last activity', 'Links'],
        rows.map((project) => [
          projectCell(project),
          cell(project.description),
          project.params === null ? 'n/a' : formatCount(project.params),
          weights(project),
          backendList(project),
          activity(project),
          links(project),
        ]),
      )}`,
    )
  }
  const integrations = projects.filter((project) => project.kind === 'integration')
  if (integrations.length > 0)
    sections.push(
      `## Integrations\n\n${table(
        ['Project', 'What it does', 'Integrates', 'Backends', 'Stars and last activity', 'Links'],
        integrations.map((project) => [
          projectCell(project),
          cell(project.description),
          project.integrates ? (names.get(project.integrates) ?? `\`${project.integrates}\``) : 'n/a',
          backendList(project),
          activity(project),
          links(project),
        ]),
      )}`,
    )
  const refreshed = `Stats refreshed ${day(ecosystem.refreshedAt)}. Stars and last activity come from each project's repository, shown as \`owner/name\`.`
  return `${frontmatter.join('\n')}\n\n${intro(projects)}\n\n${refreshed}\n\n${sections.join('\n\n')}\n`
}

if (import.meta.main) {
  const ecosystem = parseEcosystem(JSON.parse(readFileSync(`${site}${source}`, 'utf8')))
  writeFileSync(`${site}${target}`, renderEcosystem(ecosystem))
  console.log(`ecosystem: ${target} from ${source} (${ecosystem.projects.length} projects)`)
}
