// Writes the examples that /playground opens, from the library examples/ into playground/ (git ignores it). Each copy
// holds only the files that example.json names: the manifest, the model, the input, the table and the trained weights.
// The page gives the weights to app/playground/render.ts as a binary asset. train.ts and data/ stay out.
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { sealedPaths } from './sealed.ts'

/** The examples of /playground, in menu order. content/playground.md names the same folders. */
export const playgroundExamples = ['recipe-quantities', 'command-search']

const site = fileURLToPath(new URL('../', import.meta.url))
const source = `${site}../examples/`
const out = `${site}playground/`

/** The files that example.json names, with example.json itself. */
export function exampleFiles(manifest: { model: string; input: string; weights: string; table?: string }): string[] {
  return ['example.json', manifest.model, manifest.input, manifest.weights, ...(manifest.table ? [manifest.table] : [])]
}

if (import.meta.main) {
  rmSync(out, { recursive: true, force: true })
  for (const id of playgroundExamples) {
    const dir = `${source}${id}/`
    if (!existsSync(`${dir}example.json`)) throw new Error(`examples/${id}/example.json is missing.`)
    mkdirSync(`${out}${id}`, { recursive: true })
    for (const file of exampleFiles(JSON.parse(readFileSync(`${dir}example.json`, 'utf8'))))
      cpSync(`${dir}${file}`, `${out}${id}/${file}`)
  }
  const leaked = sealedPaths(out)
  if (leaked.length > 0)
    throw new Error(`playground/ must not contain data/test/ (AGENTS.md). Found: ${leaked.join(', ')}`)
  console.log(`playground: wrote ${playgroundExamples.join(', ')}`)
}
