// The playground runner on the committed examples, on the CPU: edited input changes the output, broken files give
// issues, an edited model gives the "needs training" issue, and nothing throws.

import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import render, { MANIFEST, modelFingerprint, type ExampleManifest, type Files } from '../../playground/render.ts'
import { seededWeights, tagModel } from '../runtime/model.ts'

const examples = fileURLToPath(new URL('../../examples', import.meta.url))

/** Every file of an example, as the playground passes them: text, and bytes for the weights. */
function filesOf(id: string): Record<string, string | Uint8Array> {
  const dir = join(examples, id)
  return Object.fromEntries(
    readdirSync(dir).map((name) => [
      name,
      name.endsWith('.bin') ? new Uint8Array(readFileSync(join(dir, name))) : readFileSync(join(dir, name), 'utf8'),
    ]),
  )
}

function manifestOf(files: Files): ExampleManifest {
  return JSON.parse(String(files[MANIFEST]))
}

describe('examples', () => {
  // Only the folders the playground runs: a harness package under examples/ has no example.json.
  const playable = readdirSync(examples).filter((id) => existsSync(join(examples, id, MANIFEST)))

  it('has at least two playground examples', () => {
    expect(playable.length).toBeGreaterThanOrEqual(2)
  })

  for (const id of playable) {
    it(`${id}: the committed weights were trained from the committed model file`, async () => {
      const files = filesOf(id)
      const manifest = manifestOf(files)
      expect(modelFingerprint(String(files[manifest.model]))).toBe(manifest.trained)
      const definition = (await import(join(examples, id, manifest.model))).default
      const weights = files[manifest.weights]
      if (!(weights instanceof Uint8Array)) throw new Error(`${manifest.weights} is not bytes`)
      const table = manifest.table === undefined ? undefined : String(files[manifest.table])
      const rows = table
        ?.split('\n')
        .filter((line) => line.trim() !== '')
        .map((line) => JSON.parse(line))
      const model = await loadModel(weights, { backend: 'cpu', definition, ...(rows ? { table: rows } : {}) })
      expect(model.inspect().reason).not.toMatch(/did not load/)
    })

    it(`${id}: renders the example input without issues`, async () => {
      const result = await render(filesOf(id))
      expect(result.issues).toBeUndefined()
      expect(result.html).toContain('<section data-line="1">')
    })
  }
})

describe('render, tag head', () => {
  it('tags each token, and an edited input changes the output', async () => {
    const files = filesOf('recipe-quantities')
    const before = await render({ ...files, 'input.txt': 'add 200 g of flour' })
    expect(before.issues).toBeUndefined()
    expect(before.html).not.toContain('add 200 g of flour')
    expect(before.html).toContain('<ruby data-tag="amount">200<rt>amount</rt></ruby>')
    expect(before.html).toContain('<ruby data-tag="unit">g<rt>unit</rt></ruby>')
    expect(before.html).toContain('<ruby data-tag="other">flour<rt>other</rt></ruby>')

    const after = await render({ ...files, 'input.txt': 'add 3 cups of sugar' })
    expect(after.issues).toBeUndefined()
    expect(after.html).not.toBe(before.html)
    expect(after.html).toContain('<ruby data-tag="amount">3<rt>amount</rt></ruby>')
    expect(after.html).toContain('<ruby data-tag="unit">cups<rt>unit</rt></ruby>')
  })

  it('renders a line with no tokens as empty tags, not as a ranking', async () => {
    // U+0085 is not whitespace to `trim`, so the line runs, and it is no token, so the tag head returns [].
    const result = await render({ ...filesOf('recipe-quantities'), 'input.txt': '\u0085' })
    expect(result.issues).toBeUndefined()
    expect(result.html).toContain('<p data-tags></p>')
    expect(result.html).not.toContain('data-ranking')
  })

  it('escapes the input', async () => {
    const result = await render({ ...filesOf('recipe-quantities'), 'input.txt': '<b>2 g</b>' })
    expect(result.html).not.toContain('<b>')
    expect(result.html).toContain('&#60;')
  })

  it('gives an issue for an empty input file, and for a line longer than the model reads', async () => {
    const files = filesOf('recipe-quantities')
    const empty = await render({ ...files, 'input.txt': ' \n\n' })
    expect(empty.html).toContain('input.txt')
    expect(empty.issues).toEqual([{ file: 'input.txt', message: 'Add a line to input.txt to see a prediction.' }])
    const long = Array.from({ length: 30 }, (_, index) => String(index)).join(' ')
    const result = await render({ ...files, 'input.txt': `add 2 g of salt\n${long}` })
    expect(result.issues).toEqual([
      {
        file: 'input.txt',
        line: 2,
        message: 'Only the first 24 of 30 tokens were used. Split this line to include the rest.',
      },
    ])
    expect(result.html).toContain('Split')
    expect(result.html).toContain('<section data-line="2">')
  })

  it('gives an issue for an input file that is missing or not text', async () => {
    const files = filesOf('recipe-quantities')
    expect((await render({ ...files, 'input.txt': new Uint8Array([1]) })).issues).toEqual([
      { file: 'input.txt', message: 'input.txt is missing or not text' },
    ])
  })

  it('gives the needs-training issue for an edited model definition, and none for a comment edit', async () => {
    const files = filesOf('recipe-quantities')
    const manifest = manifestOf(files)
    const source = String(files[manifest.model])
    const edited = await render({
      ...files,
      [manifest.model]: source.replace(
        "l.dense({ size: 12, activation: 'relu' })",
        "l.dense({ size: 16, activation: 'relu' })",
      ),
    })
    expect(edited.issues).toHaveLength(1)
    expect(edited.issues?.[0]?.file).toBe(manifest.model)
    expect(edited.issues?.[0]?.message).toMatch(/needs training/)
    expect(edited.html).toContain('data-needs-training')

    const labels = await render({ ...files, [manifest.model]: source.replace("'unit'", "'u nit'") })
    expect(labels.issues?.[0]?.message).toMatch(/needs training/)

    const reformatted = source.replace("'amount', 'unit'", "'amount',/* a note */\n  'unit'")
    const comment = await render({ ...files, [manifest.model]: `// a note from the reader\n${reformatted}\n\n` })
    expect(comment.issues).toBeUndefined()
  })

  it('gives the needs-training issue when a decimal token is split', async () => {
    const files = filesOf('recipe-quantities')
    const { model } = manifestOf(files)
    const source = String(files[model])
    const edited = await render({ ...files, [model]: source.replace('qatFrom: 0.7', 'qatFrom: 0 .7') })
    expect(edited.issues).toEqual([{ file: model, message: expect.stringContaining('needs training') }])
  })
})

it('ignores comments and formatting around numeric division', () => {
  expect(modelFingerprint('max: 48 / 2')).toBe(modelFingerprint('max: 48/* a note *//2'))
})

it('preserves comment-like text and escapes inside literals', () => {
  const literal = String.raw`"unit\" /* x */ // y"`
  expect(modelFingerprint(literal)).not.toBe(modelFingerprint(literal.replace('/* x */', '')))
  expect(modelFingerprint(literal)).toBe(modelFingerprint(`${literal} /* z */`))
  expect(modelFingerprint('`a // b`')).not.toBe(modelFingerprint('`a // c`'))
  expect(modelFingerprint('export default value')).not.toBe(modelFingerprint('exportdefaultvalue'))
})

describe('render, retrieve head', () => {
  it('ranks the table rows, and an edited input changes the ranking', async () => {
    const files = filesOf('command-search')
    const find = await render({ ...files, 'input.txt': 'search for a word' })
    expect(find.issues).toBeUndefined()
    expect(find.html).toContain('Score')
    expect(find.html.match(/<span data-score>Score /g)).toHaveLength(3)
    expect(find.html).toContain('search for a word')
    expect(find.html).toMatch(/<ol data-ranking><li><code>find-text<\/code>/)
    const zoom = await render({ ...files, 'input.txt': 'make the font bigger' })
    expect(zoom.html).toMatch(/<ol data-ranking><li><code>zoom-in<\/code>/)
  })

  it('gives an issue with the line for a broken table row', async () => {
    const files = filesOf('command-search')
    const table = `${String(files['table.jsonl'])}{"id": "broken"\n`
    const result = await render({ ...files, 'table.jsonl': table })
    expect(result.issues).toEqual([
      {
        file: 'table.jsonl',
        line: 17,
        message: 'This line is not valid JSON. Enter one JSON object per line with an "id" and "text".',
      },
    ])
    expect(result.html).toContain('<ol data-ranking>')
  })

  it('warns when a query exceeds the loaded model limit and still renders the ranking', async () => {
    const result = await render({ ...filesOf('command-search'), 'input.txt': 'word '.repeat(13) })
    expect(result.issues).toEqual([
      {
        file: 'input.txt',
        line: 1,
        message: 'Only the first 12 of 13 tokens were used. Split this line to include the rest.',
      },
    ])
    expect(result.html).toContain('<ol data-ranking>')
  })

  it('points to the manifest when the table setting is missing', async () => {
    const files = filesOf('command-search')
    const { table: _table, ...manifest } = manifestOf(files)
    const result = await render({ ...files, [MANIFEST]: JSON.stringify(manifest) })
    expect(result.issues).toEqual([{ file: MANIFEST, message: expect.stringMatching(/^RUN_TABLE_MISSING:/) }])
  })

  it('reuses the cached model across repeated renders without leaking issues or stale state', async () => {
    const files = filesOf('command-search')
    const longLine = await render({ ...files, 'input.txt': 'word '.repeat(13) })
    expect(longLine.issues).toHaveLength(1)

    const cleanA = await render({ ...files, 'input.txt': 'search for a word' })
    expect(cleanA.issues).toBeUndefined()
    expect(cleanA.html).toMatch(/<ol data-ranking><li><code>find-text<\/code>/)

    const cleanB = await render({ ...files, 'input.txt': 'search for a word' })
    expect(cleanB).toEqual(cleanA)
  })

  it('invalidates the cache when weights are mutated in place', async () => {
    const files = filesOf('command-search')
    const weights = files['weights.bin']
    if (!(weights instanceof Uint8Array)) throw new Error('weights.bin is not bytes')
    const first = await render({ ...files, 'weights.bin': weights, 'input.txt': 'search for a word' })
    expect(first.issues).toBeUndefined()

    // Mutate the same Uint8Array instance in place so reference equality would have returned the stale model.
    weights[0] = (weights[0]! ^ 0xff) & 0xff
    const mutated = await render({ ...files, 'weights.bin': weights, 'input.txt': 'search for a word' })
    expect(mutated.issues?.[0]).toMatchObject({ file: 'weights.bin', message: expect.stringMatching(/^WEIGHTS_/) })
  })

  it('invalidates the cache when the table changes and renders only the top three matches', async () => {
    const files = filesOf('command-search')
    const first = await render({ ...files, 'input.txt': 'search for a word' })
    expect(first.issues).toBeUndefined()
    expect(first.html).toContain('<code>find-text</code>')

    const updatedTable = [
      ...String(files['table.jsonl'])
        .trim()
        .split('\n')
        .map((line) =>
          line.includes('"find-text"') ? JSON.stringify({ id: 'find-text', text: 'updated search label' }) : line,
        ),
      ...Array.from({ length: 80 }, (_, index) =>
        JSON.stringify({ id: `extra-${index}`, text: `extra command ${index}` }),
      ),
    ].join('\n')
    const second = await render({
      ...files,
      'table.jsonl': `${updatedTable}\n`,
      'input.txt': 'search for a word',
    })
    expect(second.issues).toBeUndefined()
    expect(second.html).toContain('updated search label')
    expect(second.html.match(/<li>/g)).toHaveLength(3)
  })

  it('keeps reporting broken table lines on repeated cached renders', async () => {
    const files = filesOf('command-search')
    const table = `${String(files['table.jsonl'])}{"id": "broken"\n`
    const first = await render({ ...files, 'table.jsonl': table, 'input.txt': 'search for a word' })
    const second = await render({ ...files, 'table.jsonl': table, 'input.txt': 'make the font bigger' })
    const expectedIssue = [
      {
        file: 'table.jsonl',
        line: 17,
        message: 'This line is not valid JSON. Enter one JSON object per line with an "id" and "text".',
      },
    ]
    expect(first.issues).toEqual(expectedIssue)
    expect(second.issues).toEqual(expectedIssue)
    expect(second.html).toMatch(/<ol data-ranking><li><code>zoom-in<\/code>/)
  })
})

describe('render, pooled head', () => {
  it('uses the token limit, not the number of numeric outputs', async () => {
    const files = filesOf('recipe-quantities')
    const { weights } = manifestOf(files)
    const { bytes } = seededWeights({ ...tagModel, head: { kind: 'pooled', outputs: 2 } })
    const result = await render({ ...files, [weights]: bytes, 'input.txt': `one two three\n${'word '.repeat(9)}` })
    expect(result.issues).toEqual([
      {
        file: 'input.txt',
        line: 2,
        message: 'Only the first 8 of 9 tokens were used. Split this line to include the rest.',
      },
    ])
    expect(result.html).toContain('<ol data-values>')
    expect(result.html).toContain('Split')
    expect(result.html).toContain('<section data-line="2">')
  })
})

describe('render, broken files', () => {
  it('never throws: a missing manifest, weights that are not a weights file, or no files at all give an issue', async () => {
    expect((await render({})).issues?.[0]?.file).toBe(MANIFEST)
    expect((await render({ [MANIFEST]: '{' })).issues?.[0]?.message).toMatch(/not valid JSON/)
    const files = filesOf('recipe-quantities')
    const garbage = await render({ ...files, 'weights.bin': new Uint8Array([1, 2, 3]) })
    expect(garbage.issues?.[0]).toMatchObject({ file: 'weights.bin', message: expect.stringMatching(/^WEIGHTS_/) })
    expect((await render({ ...files, 'weights.bin': 'text' })).issues?.[0]?.file).toBe('weights.bin')
    const inherited = JSON.stringify({ ...manifestOf(files), input: 'toString' })
    expect((await render({ ...files, [MANIFEST]: inherited })).issues).toEqual([
      { file: 'toString', message: 'toString is missing or not text' },
    ])
  })

  it('imports nothing but the gpu-engine root entry', () => {
    const source = readFileSync(fileURLToPath(new URL('../../playground/render.ts', import.meta.url)), 'utf8')
    const specifiers = [...source.matchAll(/\bfrom\s*['"]([^'"]+)['"]/g)].map((match) => match[1])
    expect(new Set(specifiers)).toEqual(new Set(['gpu-engine']))
  })
})
