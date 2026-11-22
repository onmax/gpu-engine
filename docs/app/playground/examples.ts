import { fetchSnapshot } from '@vite-hub/web-container'
import { z } from 'zod'

export type Files = Record<string, string>

/** A piece of a line of copy: plain text, or inline code that was between backticks. */
export interface Part {
  text: string
  code: boolean
}

export interface Example {
  name: string
  /** The three editable files: `<name>.model.ts`, `<name>.eval.ts` and `decode.ts`. */
  files: Files
  /** The first line of the model file's header comment. */
  about: Part[]
  /** The header line that starts with "Try:", without the prefix. */
  prompt: Part[]
}

// Only the three editable files of each example. A data/ folder is never read, so data/test/ never reaches the browser.
const exampleSources = import.meta.glob<string>(
  ['../../examples/*/*.model.ts', '../../examples/*/*.eval.ts', '../../examples/*/decode.ts'],
  { query: '?raw', import: 'default', eager: true },
)
const templateSources = import.meta.glob<string>('../../playground/template/*', {
  query: '?raw',
  import: 'default',
  eager: true,
})

/** The container's own files: the check server, its package.json and the tsconfig. The file tree does not list them. */
export const template: Files = Object.fromEntries(
  Object.entries(templateSources).map(([path, source]) => [path.split('/').at(-1)!, source]),
)

const order = ['time-tags', 'intent', 'color']

// Splits Markdown inline code out of a line, so `'day'` renders as code and not with its backticks.
function parts(line: string): Part[] {
  return line
    .split('`')
    .map((text, index) => ({ text, code: index % 2 === 1 }))
    .filter((part) => part.text !== '')
}

// `<name>.model.ts` opens with a comment: what the model does, then a line that starts with "Try:".
function header(source: string) {
  const lines = source
    .split('\n')
    .filter((line) => line.startsWith('//'))
    .map((line) => line.replace(/^\/\/\s?/, ''))
  const prompt = (lines.find((line) => line.startsWith('Try:')) ?? '').replace(/^Try:\s*/, '')
  return {
    about: parts(lines.filter((line) => !line.startsWith('Try:')).join(' ')),
    prompt: parts(prompt.charAt(0).toUpperCase() + prompt.slice(1)),
  }
}

const byExample = new Map<string, Files>()
for (const [path, source] of Object.entries(exampleSources)) {
  const [name, file] = path.split('/').slice(-2)
  if (name === undefined || file === undefined) continue
  byExample.set(name, { ...byExample.get(name), [file]: source })
}

export const examples: Example[] = [...byExample.entries()]
  .sort(([a], [b]) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99))
  .map(([name, files]) => ({ name, files, ...header(files[`${name}.model.ts`] ?? '') }))

/** The editable files in the order the tree lists them: the model, its eval, then decode.ts. */
export function editable(example: Example) {
  return [`${example.name}.model.ts`, `${example.name}.eval.ts`, 'decode.ts'].filter(
    (path) => example.files[path] !== undefined,
  )
}

const snapshotManifest = z.object({ sha256: z.string(), parts: z.array(z.string()) })

// One snapshot holds typescript and the type declarations of gpu-engine, so the container starts without an install
// and switching examples keeps it running.
export async function snapshot() {
  const manifest = snapshotManifest.parse(await (await fetch('/_playground/snapshot.json')).json())
  return fetchSnapshot(manifest.parts, { cache: 'gpu-engine-playground', sha256: manifest.sha256 })
}

/** What the check server in the container writes after each run. */
export const checkState = z.object({
  version: z.number(),
  status: z.enum(['checking', 'ok', 'errors']),
  errors: z.array(
    z.object({ file: z.string(), line: z.number(), column: z.number(), code: z.number(), message: z.string() }),
  ),
  files: z.array(z.string()),
})
export type CheckState = z.infer<typeof checkState>

export const stateFile = 'node_modules/.check/state.json'
