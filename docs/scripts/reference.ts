// Writes the two reference pages from the library's own Markdown, so the library stays their single source:
// docs/layers.md (the layer catalog SPEC section 5 points at) and docs/diagnostics.md
// (generated there from src/errors.ts). The output in content/ is gitignored.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))

interface Page {
  source: string
  target: string
  title: string
  description: string
  order: number
  icon: string
}

export const pages: Page[] = [
  {
    source: 'layers.md',
    target: 'content/docs/reference/layers.md',
    title: 'Layer catalog',
    description:
      'The four layers and the tag, pooled and retrieve heads: what each computes, int6 byte and multiply-add costs, initial values, when it helps or does not, starting layouts and tuning.',
    order: 1,
    icon: 'i-lucide-layers',
  },
  {
    source: 'diagnostics.md',
    target: 'content/docs/reference/diagnostics.md',
    title: 'Diagnostics',
    description: 'Every diagnostic code gpu-engine reports, with why it happens and how to fix it.',
    order: 3,
    icon: 'i-lucide-alert-triangle',
  },
]

// Notes written for people editing the library repository. The site's readers cannot open its files, so each pattern
// matches the note by its shape, not its exact words, and keeps matching when the sentence around it is reworded.
const repoNotes: [RegExp, string][] = [
  // docs/diagnostics.md: "Generated from `src/errors.ts`, ... by `pnpm docs:diagnostics`; do not edit by hand."
  [/Generated from `src\/[^\n]*?do not edit by hand\./g, "Generated from the library's diagnostic registry."],
  // docs/layers.md names the repository test that proves a claim: "(`test/gpu/conv.test.ts`)" or "(`test/x.test.ts`, ..."
  [/ in this repository \(`test\/[^`]+`\)/g, ''],
  [/ \(`test\/[^`]+`\)/g, ''],
  [/\(`test\/[^`]+`, /g, '('],
  [/ in this repository/g, ' in the gpu-engine source'],
]

/** The text without the notes written for the library repository. */
export function dropRepoNotes(text: string): string {
  let out = text
  for (const [pattern, to] of repoNotes) out = out.replace(pattern, to)
  return out
}

/** The page body: the source without its `# Title` line, with links into the repository turned into plain text. */
export function body(markdown: string): string {
  let text = dropRepoNotes(markdown.replace(/^# .*\n+/, ''))
  // A link to a repository file or to github.com keeps its text. Site pages (`/docs/...`) and anchors stay links.
  text = text.replace(/(?<!!)\[([^\]]+)\]\(([^)\s]+)\)/g, (link, label: string, target: string) =>
    target.startsWith('/') || target.startsWith('#') || (/^https?:/.test(target) && !target.includes('github.com'))
      ? link
      : label,
  )
  return text.replaceAll('SPEC.md', 'SPEC').trim()
}

export function render(page: Page, markdown: string): string {
  const frontmatter = [
    '---',
    `title: ${JSON.stringify(page.title)}`,
    `description: ${JSON.stringify(page.description)}`,
    `navigation.order: ${page.order}`,
    `icon: ${page.icon}`,
    '---',
  ]
  return `${frontmatter.join('\n')}\n\n${body(markdown)}\n`
}

if (import.meta.main) {
  for (const page of pages) {
    const target = `${root}${page.target}`
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, render(page, readFileSync(`${root}${page.source}`, 'utf8')))
    console.log(`reference: ${page.target} from ${page.source}`)
  }
}
