import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import type { WorkspaceExample } from '@vite-hub/ui/workspace'
import { describe, expect, test } from 'vitest'
import render from '../app/playground/render.ts'
import { exampleFiles, playgroundExamples } from '../scripts/playground.ts'

const root = fileURLToPath(new URL('../', import.meta.url))
const read = (path: string) => readFileSync(`${root}${path}`, 'utf8')

/** An example as the page passes it: the text files, and `weights.bin` as a binary asset. */
function exampleOf(id: string): { files: Record<string, string>; example: WorkspaceExample } {
  const dir = `../examples/${id}/`
  const manifest = JSON.parse(read(`${dir}example.json`))
  const files = Object.fromEntries(
    exampleFiles(manifest)
      .filter((file) => file !== manifest.weights)
      .map((file) => [file, read(`${dir}${file}`)]),
  )
  const assets = { [manifest.weights]: new Uint8Array(readFileSync(`${root}${dir}${manifest.weights}`)) }
  return { files, example: { id, label: id, files, assets } }
}

test('the page opens the examples that scripts/playground.ts writes, with render, a read-only model and Notes', () => {
  const page = read('content/playground.md')
  expect(page).toMatch(/^layout: playground$/m)
  expect(page).toMatch(/^render: app\/playground\/render\.ts$/m)
  expect([...page.matchAll(/^ {4}dir: playground\/(.+)$/gm)].map((match) => match[1])).toEqual(playgroundExamples)
  expect([...page.matchAll(/^ {4}readonly: \[(.+)\]$/gm)].map((match) => match[1])).toEqual(
    playgroundExamples.map((id) => `${id}.model.ts`),
  )
  expect(page).toMatch(/^ {2}- \{ value: notes, label: Notes \}$/m)
})

// The training script and data/ never reach the browser, so data/test/ cannot.
test('an example copy holds its manifest, model, input, table and weights only', () => {
  for (const id of playgroundExamples) {
    const files = exampleFiles(JSON.parse(read(`../examples/${id}/example.json`)))
    expect(files).toContain('weights.bin')
    expect(files).not.toContain('train.ts')
    expect(files.some((file) => file.includes('data/'))).toBe(false)
  }
})

describe.each(playgroundExamples)('%s', (id) => {
  test('renders every input line with no issue', async () => {
    const { files, example } = exampleOf(id)
    const result = await render(files, { example })
    expect(result.issues).toEqual([])
    const lines = files['input.txt']!.split('\n').filter((line) => line.trim() !== '').length
    expect(result.html.match(/<section data-line=/g)).toHaveLength(lines)
  })

  test('an edited input changes the output', async () => {
    const { files, example } = exampleOf(id)
    const before = await render(files, { example })
    const after = await render({ ...files, 'input.txt': 'add 3 cups of sugar\n\nopen the settings' }, { example })
    expect(after.issues).toEqual([])
    expect(after.html).not.toBe(before.html)
    expect(after.html).toContain('Line 3')
    expect(after.html).not.toContain('Line 2')
    expect(after.html).toContain(id === 'command-search' ? 'open the settings' : '>settings<')
  })

  test('an edited model gives the needs training issue on the model file', async () => {
    const { files, example } = exampleOf(id)
    const model = `${id}.model.ts`
    const result = await render(
      { ...files, [model]: files[model]!.replace('defineModel({', 'defineModel({\n  seed: 7,') },
      { example },
    )
    expect(result.html).toContain('data-needs-training')
    expect(result.issues).toEqual([
      expect.objectContaining({ file: model, message: expect.stringContaining('The model definition changed') }),
    ])
  })

  test('missing weights are an issue, not a throw', async () => {
    const { files, example } = exampleOf(id)
    const result = await render(files, { example: { ...example, assets: {} } })
    expect(result.issues?.[0]?.message).toContain('weights.bin')
  })
})

test('a missing manifest is an issue, not a throw', async () => {
  const result = await render({ 'input.txt': 'hello' }, { example: { id: 'empty', label: 'Empty' } })
  expect(result.html).toContain('example.json')
  expect(result.html).toContain('Issues')
  expect(result.issues?.[0]?.message).toContain('example.json')
})

test('a broken table shows the blocking issue as text in Output', async () => {
  const { files, example } = exampleOf('command-search')
  const result = await render({ ...files, 'table.jsonl': 'oops' }, { example })
  expect(result.html).toContain('table.jsonl')
  expect(result.html).toContain('Line 1')
  expect(result.html).toContain('not valid JSON')
})

test('a missing input takes priority over a skipped table row', async () => {
  const { files, example } = exampleOf('command-search')
  delete files['input.txt']
  const result = await render({ ...files, 'table.jsonl': files['table.jsonl'] + '\noops' }, { example })
  expect(result.issues).toHaveLength(2)
  expect(result.html).toContain('input.txt is missing')
  expect(result.html).not.toContain('not valid JSON')
})
