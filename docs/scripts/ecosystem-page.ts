// Writes the Ecosystem page, content/ecosystem.md at /ecosystem, from docs/ecosystem.json, which `pnpm ecosystem`
// syncs from the list repository. The page is gitignored. It links each project to its homepage and its npm page and
// shows the repository slug as text: the site links to no github.com page (AGENTS.md). The shape check refuses a
// homepage or npm name that is unsafe in a link and any printed field that names github.com, and every other string
// is escaped, so a record can add no Markdown, HTML or component of its own.
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { categories, type Ecosystem, parseEcosystem, type Project } from './ecosystem.ts'
import { formatBytes, formatCount } from './format.ts'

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

// Every ASCII punctuation mark that starts Markdown, HTML or component syntax (`:name`, `{attrs}`, `[span]`). A
// backslash escape prints each one as itself, and an escaped `:` also stops a bare URL from becoming a link.
const specials = /[\\`*_{}[\]()<>#+!|~&$^=:]/g
/** A string from ecosystem.json as literal Markdown text on one line. */
export const escapeText = (text: string) => text.replace(/\r\n?|\n/g, ' ').replace(specials, '\\$&')

const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`
const day = (iso: string) => new Date(iso).toISOString().slice(0, 10)
const joinList = (items: string[]) =>
  items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items.at(-1)}`
const sentence = (parts: string[]) => (parts.length > 0 ? `${parts.join(', ')}.` : null)

function facts(project: Project, names: Map<string, string>): string | null {
  const parts: string[] = []
  if (project.integrates) {
    const name = names.get(project.integrates)
    parts.push(`Integrates ${name === undefined ? `\`${project.integrates}\`` : escapeText(name)}`)
  }
  if (project.params !== null) parts.push(`${formatCount(project.params)} params`)
  const weights = [
    project.weightsBytes === null ? null : formatBytes(project.weightsBytes),
    project.precision === null ? null : escapeText(project.precision),
  ]
  const weightText = weights.filter((part) => part !== null).join(' ')
  if (weightText) parts.push(weightText)
  parts.push(joinList(project.backends.map((backend) => backendLabels[backend])))
  return sentence(parts)
}

function activity(project: Project): string | null {
  const { stars, pushedAt, archived } = project.stats
  const parts: string[] = []
  if (stars !== null) parts.push(`${formatCount(stars)} ${stars === 1 ? 'star' : 'stars'}`)
  if (pushedAt) parts.push(`${parts.length > 0 ? 'last' : 'Last'} push ${day(pushedAt)}`)
  if (archived) parts.push(parts.length > 0 ? 'archived' : 'Archived')
  return sentence(parts)
}

/** The parsed absolute URL, with `&` written as `&amp;` so Markdown never decodes an entity in the query. */
function destination(homepage: string): string {
  return new URL(homepage).href.replaceAll('&', '&amp;')
}

function links(project: Project): string | null {
  const out: string[] = []
  if (project.homepage) out.push(`[demo](${destination(project.homepage)})`)
  if (project.npm) out.push(`[npm](https://www.npmjs.com/package/${project.npm})`)
  return out.length > 0 ? out.join(', ') : null
}

/** One list item on two lines: name, slug and description, then facts, activity and links. */
function entry(project: Project, names: Map<string, string>): string {
  const first = `- **${escapeText(project.name)}** \`${project.repo}\`: ${escapeText(project.description)}`
  const second = [facts(project, names), activity(project), links(project)].filter((part) => part !== null)
  return second.length > 0 ? `${first}\\\n  ${second.join(' ')}` : first
}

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

/**
 * The page's Markdown for an already checked ecosystem.json. The sync dropped the banned entries and `pnpm leak`
 * checks the file, so the page renders every entry and the build needs no pattern.
 */
export function renderEcosystem(ecosystem: Ecosystem): string {
  const { projects } = ecosystem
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
    const entries = projects.filter((project) => project.kind !== 'integration' && project.category === category)
    if (entries.length > 0)
      sections.push(`## ${headings[category]}\n\n${entries.map((project) => entry(project, names)).join('\n')}`)
  }
  const integrations = projects.filter((project) => project.kind === 'integration')
  if (integrations.length > 0)
    sections.push(`## Integrations\n\n${integrations.map((project) => entry(project, names)).join('\n')}`)
  const refreshed = `Stats refreshed ${day(ecosystem.refreshedAt)}. Stars and last activity come from each project's repository, shown as \`owner/name\`.`
  return `${frontmatter.join('\n')}\n\n${intro(projects)}\n\n${refreshed}\n\n${sections.join('\n\n')}\n`
}

if (import.meta.main) {
  const ecosystem = parseEcosystem(JSON.parse(readFileSync(`${site}${source}`, 'utf8')))
  writeFileSync(`${site}${target}`, renderEcosystem(ecosystem))
  console.log(`ecosystem: ${target} from ${source} (${ecosystem.projects.length} projects)`)
}
