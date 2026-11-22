// The shipped docs stay true: every link resolves, every CLI flag they mention exists, the cost formulas in
// docs/layers.md and the layouts in the skill match plan(), and the worked example in docs/weights-format.md is the
// encoder's output.

import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, relative, resolve, sep } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import { main } from '../src/cli/main.ts'
import { features as f, heads as h, int6, layers as l } from '../src/define.ts'
import { definitionJson, plan } from '../src/kit/plan.ts'
import { encode, toWeightsFile } from '../src/kit/weights.ts'
import type { CanonicalDefinition, OpPlan } from '../src/types.ts'

const repo = resolve(import.meta.dirname, '..')

function markdownIn(dir: string): string[] {
  return readdirSync(join(repo, dir), { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.md'))
    .map((entry) => relative(repo, join(entry.parentPath, entry.name)).split(sep).join('/'))
}

/** Every doc the package ships: the README, llms.txt, the skill, docs/*.md and docs/measurements/. The site's pages
 * under docs/content/ are not shipped and link by site URL. */
const docs = [
  'README.md',
  'llms.txt',
  'skills/gpu-engine/SKILL.md',
  ...markdownIn('docs'),
  ...markdownIn('docs/measurements'),
].toSorted()

function read(path: string): string {
  return readFileSync(join(repo, path), 'utf8')
}

const FENCE = /^```[^\n]*\n([\s\S]*?)^```$/gmu

/** The text of every fenced block and every inline code span. */
function codeOf(text: string): string[] {
  const blocks = [...text.matchAll(FENCE)].map((match) => match[1] ?? '')
  const prose = text.replaceAll(FENCE, '')
  const spans = [...prose.matchAll(/`([^`\n]+)`/gu)].map((match) => match[1] ?? '')
  return [...blocks, ...spans]
}

/** Prose without code, where a link is a link. */
function proseOf(text: string): string {
  return text.replaceAll(FENCE, '').replaceAll(/`[^`\n]+`/gu, '')
}

/** GitHub's heading anchor: lowercase, punctuation dropped except `-` and `_`, spaces to `-`. */
function slug(heading: string): string {
  return heading
    .trim()
    .toLowerCase()
    .replaceAll(/[^\p{L}\p{N}\s_-]/gu, '')
    .replaceAll(/\s/gu, '-')
}

function anchorsOf(text: string): Set<string> {
  return new Set([...proseOf(text).matchAll(/^#{1,6} (.+)$/gmu)].map((match) => slug(match[1] ?? '')))
}

interface Link {
  readonly doc: string
  readonly target: string
}

function linksOf(doc: string): Link[] {
  const prose = proseOf(read(doc))
  const markdown = [...prose.matchAll(/\]\(([^)\s]+)\)/gu)].map((match) => match[1] ?? '')
  const html = [...prose.matchAll(/\b(?:src|href)="([^"]+)"/gu)].map((match) => match[1] ?? '')
  return [...markdown, ...html].map((target) => ({ doc, target }))
}

const links = docs.flatMap(linksOf).filter(({ target }) => !/^[a-z]+:/u.test(target))

/** Paths `pnpm pack` ships: package.json `files`, plus what npm always adds. */
function shipped(path: string): boolean {
  const manifest: unknown = JSON.parse(read('package.json'))
  const files =
    typeof manifest === 'object' && manifest !== null && 'files' in manifest && Array.isArray(manifest.files)
      ? manifest.files.map(String)
      : []
  return [...files, 'README.md', 'LICENSE', 'package.json'].some((entry) => {
    // `docs/*.md`: the Markdown files directly in docs/, not the site under it
    if (entry.endsWith('/*.md')) {
      const dir = entry.slice(0, -'*.md'.length)
      return path.startsWith(dir) && path.endsWith('.md') && !path.slice(dir.length).includes('/')
    }
    return path === entry || path.startsWith(`${entry}/`)
  })
}

describe('doc links', () => {
  it('finds links to check', () => {
    expect(links.length).toBeGreaterThan(20)
  })

  it.each(links.map((link) => [`${link.doc} -> ${link.target}`, link] as const))('%s resolves', (_name, link) => {
    const [path = '', anchor] = link.target.split('#')
    const file = path === '' ? join(repo, link.doc) : resolve(dirname(join(repo, link.doc)), path)
    expect(existsSync(file), `${link.target} does not exist`).toBe(true)
    if (anchor !== undefined && statSync(file).isFile()) {
      expect([...anchorsOf(readFileSync(file, 'utf8'))]).toContain(anchor)
    }
    // A shipped doc only links to shipped files, so its links also resolve inside the installed package. The README
    // is exempt: its banner lives in .github/ and the README is read on the repository page.
    if (shipped(link.doc) && link.doc !== 'README.md') {
      const target = relative(repo, file).split(sep).join('/')
      expect(shipped(target), `${link.doc} links to ${target}, which the package does not ship`).toBe(true)
    }
  })
})

/** The output of one CLI call that must exit 0. */
async function capture(argv: string[]): Promise<string> {
  const lines: string[] = []
  const code = await main(argv, {
    cwd: repo,
    print: (line) => lines.push(line),
    printError: (line) => lines.push(line),
  })
  expect(code).toBe(0)
  return lines.join('\n')
}

/** Flags per command, read from the CLI's own help. */
async function cliFlags(): Promise<Map<string, Set<string>>> {
  const commands = [...(await capture(['--help'])).matchAll(/^ {2}([a-z]+) {2,}/gmu)].map((match) => match[1] ?? '')
  const flags = new Map<string, Set<string>>()
  for (const command of commands) {
    const help = await capture([command, '--help'])
    flags.set(command, new Set(['help', ...[...help.matchAll(/--([a-z][a-z-]*)/gu)].map((match) => match[1] ?? '')]))
  }
  return flags
}

interface Mention {
  readonly doc: string
  readonly command: string | undefined
  readonly flag: string
  readonly text: string
}

/** Every flag the docs pass to a command (`gpu-engine loop --log x`, `` `loop --fail` ``) or name alone (`--status`). */
function mentions(commands: readonly string[]): Mention[] {
  const startsWithCommand = new RegExp(`^(${commands.join('|')})(?:\\s|$)`, 'u')
  const found: Mention[] = []
  for (const doc of docs) {
    for (const code of codeOf(read(doc))) {
      for (const line of code.split('\n')) {
        const invocation = /(?:gpu-engine|cli\.mjs)\s+([a-z]+)\b([^#;|&]*)/u.exec(line)
        const leading = startsWithCommand.exec(line)
        if (invocation) {
          for (const flag of (invocation[2] ?? '').matchAll(/(?:^|\s)--([a-z][a-z-]*)/gu)) {
            found.push({ doc, command: invocation[1], flag: flag[1] ?? '', text: line })
          }
          if (!commands.includes(invocation[1] ?? '')) found.push({ doc, command: invocation[1], flag: '', text: line })
        } else if (leading) {
          for (const flag of line.matchAll(/(?:^|\s)--([a-z][a-z-]*)/gu)) {
            found.push({ doc, command: leading[1], flag: flag[1] ?? '', text: line })
          }
        } else {
          const alone = /^--([a-z][a-z-]*)/u.exec(line)
          if (alone) found.push({ doc, command: undefined, flag: alone[1] ?? '', text: line })
        }
      }
    }
  }
  return found
}

describe('CLI flags in the docs', () => {
  it('every command and flag the docs mention exists in the CLI', async () => {
    const flags = await cliFlags()
    const all = new Set([...flags.values()].flatMap((set) => [...set]))
    const found = mentions([...flags.keys()])
    expect(found.length).toBeGreaterThan(20)
    const missing = found.filter(({ command, flag }) =>
      command === undefined ? !all.has(flag) : !(flags.get(command)?.has(flag) ?? false),
    )
    expect(missing.map(({ doc, command, flag, text }) => `${doc}: ${command ?? '?'} --${flag} in "${text}"`)).toEqual(
      [],
    )
  })

  it('docs/cli.md documents every flag of every command', async () => {
    const flags = await cliFlags()
    const cli = read('docs/cli.md')
    for (const [command, set] of flags) {
      const section = cli.split(/^## /mu).find((part) => part.startsWith(`${command}\n`)) ?? ''
      expect(section, `docs/cli.md has no section for ${command}`).not.toBe('')
      for (const flag of set) if (flag !== 'help') expect(section, `${command} --${flag}`).toContain(`--${flag}`)
    }
  })
})

/** Evaluates a cost formula: integers, names, `+ - * /`, parentheses and `ceil(...)`. */
function evaluate(formula: string, scope: Readonly<Record<string, number>>): number {
  const tokens = formula.match(/\d+|[a-z]+|[-+*/()]/giu) ?? []
  expect(tokens.join(''), `unexpected characters in ${formula}`).toBe(formula.replaceAll(/\s/gu, ''))
  let at = 0
  const next = (): string => tokens[at++] ?? ''
  const peek = (): string => tokens[at] ?? ''
  const primary = (): number => {
    const token = next()
    if (token === '(') {
      const value = sum()
      expect(next()).toBe(')')
      return value
    }
    if (token === 'ceil') {
      expect(next()).toBe('(')
      const value = sum()
      expect(next()).toBe(')')
      return Math.ceil(value)
    }
    if (/^\d+$/u.test(token)) return Number(token)
    const value = scope[token]
    expect(value, `${formula} uses ${token}, which has no value`).toBeTypeOf('number')
    return value ?? Number.NaN
  }
  const product = (): number => {
    let value = primary()
    while (peek() === '*' || peek() === '/') value = next() === '*' ? value * primary() : value / primary()
    return value
  }
  const sum = (): number => {
    let value = product()
    while (peek() === '+' || peek() === '-') value = next() === '+' ? value + product() : value - product()
    return value
  }
  const value = sum()
  expect(at, `trailing tokens in ${formula}`).toBe(tokens.length)
  return value
}

/** The first code span of a table cell. */
function formulaOf(cell: string): string {
  return /`([^`]+)`/u.exec(cell)?.[1] ?? ''
}

function tableRows(text: string): string[][] {
  return text
    .split('\n')
    .filter((line) => line.startsWith('|') && !/^\|[\s:|-]+\|$/u.test(line))
    .map((line) =>
      line
        .slice(1, -1)
        .split('|')
        .map((cell) => cell.trim()),
    )
}

const docKinds: Readonly<Record<string, string>> = {
  embed: 'embed',
  conv: 'conv',
  dense: 'dense',
  biScan: 'biScan',
  'tag head': 'tag',
  'pooled head': 'pooled',
  'retrieve head': 'retrieve',
}

/** The names a formula may use for one planned op, from the op and the plan. */
function scopeOf(op: OpPlan, rows: number, slots: number): Record<string, number> {
  const spec = op.spec
  const scope: Record<string, number> = { in: op.inWidth, rows, slots }
  if ('size' in spec) scope.size = spec.size
  if ('taps' in spec) scope.taps = spec.taps
  if (spec.kind === 'tag') scope.labels = spec.labels.length
  if (spec.kind === 'pooled') scope.out = 'labels' in spec ? spec.labels.length : spec.outputs
  if (spec.kind === 'retrieve') scope.out = spec.size
  return scope
}

const tokens = (max: number) =>
  f.tokens({ max, rows: [f.shape(), f.hash({ buckets: 64, k: 3 }), f.flag({ name: 'x' })] })
const quant = int6({ qatFrom: 0.7 })

const definitions: readonly CanonicalDefinition[] = [
  {
    name: 'every-layer',
    input: tokens(8),
    net: [l.embed({ size: 10 }), l.conv({ taps: 5 }), l.biScan({ size: 6 }), l.dense({ size: 7, activation: 'tanh' })],
    head: h.tag({ labels: ['a', 'b', 'c', 'd'] }),
    quant,
  },
  {
    name: 'class',
    input: tokens(5),
    net: [l.embed({ size: 9 }), l.dense({ size: 5, activation: 'relu' })],
    head: h.pooled({ labels: ['a', 'b', 'c'] }),
    quant,
  },
  {
    name: 'values',
    input: tokens(5),
    net: [l.embed({ size: 6 }), l.conv({ taps: 3 })],
    head: h.pooled({ outputs: 2 }),
    quant,
  },
  {
    name: 'rank',
    input: tokens(6),
    net: [l.embed({ size: 8 }), l.biScan({ size: 3 })],
    head: h.retrieve({ size: 11 }),
    quant,
  },
]

describe('docs/layers.md formulas', () => {
  const layers = read('docs/layers.md')
  const sections = new Map(
    layers
      .split(/^## /mu)
      .slice(1)
      .map((part) => [part.slice(0, part.indexOf('\n')).trim(), part] as const),
  )
  const summary = new Map(tableRows(layers.split(/^## /mu)[0] ?? '').map((cells) => [formulaOf(cells[0] ?? ''), cells]))

  it('has a section for every op kind', () => {
    expect([...sections.keys()]).toEqual(expect.arrayContaining(Object.keys(docKinds)))
  })

  it.each(definitions.map((definition) => [definition.name, definition] as const))(
    'every formula matches plan() for %s',
    (_name, definition) => {
      const modelPlan = plan(definition)
      for (const op of modelPlan.ops) {
        const heading = Object.keys(docKinds).find((key) => docKinds[key] === op.spec.kind) ?? ''
        const cells = new Map(tableRows(sections.get(heading) ?? '').map(([name = '', cell = '']) => [name, cell]))
        const scope = scopeOf(op, modelPlan.rows, modelPlan.slots)
        const parameters = op.tensors.reduce((total, tensor) => total + tensor.length, 0)
        const bytes = op.tensors.reduce((total, tensor) => total + Math.ceil((6 * tensor.length) / 8), 0)
        const where = `${heading} in ${definition.name}`
        expect(evaluate(formulaOf(cells.get('Parameters') ?? ''), scope), `parameters of ${where}`).toBe(parameters)
        expect(evaluate(formulaOf(cells.get('Bytes (int6, packed)') ?? ''), scope), `bytes of ${where}`).toBe(bytes)
        expect(evaluate(formulaOf(cells.get('Multiply-adds per token') ?? ''), scope), `macs of ${where}`).toBe(op.macs)
        const [, width = '', summaryParameters = '', summaryMacs = ''] = summary.get(op.spec.kind) ?? []
        expect(evaluate(formulaOf(width), scope), `summary width of ${where}`).toBe(op.outWidth)
        expect(evaluate(formulaOf(summaryParameters), scope), `summary parameters of ${where}`).toBe(parameters)
        expect(evaluate(formulaOf(summaryMacs), scope), `summary macs of ${where}`).toBe(op.macs)
      }
    },
  )
})

/** The feature rows every starting layout in the skill uses. */
function starter(max: number) {
  return f.tokens({ max, rows: [f.shape(), f.hash({ buckets: 256, k: 2 })] })
}

describe('the skill', () => {
  const skill = read('skills/gpu-engine/SKILL.md')
  const rows = tableRows(skill.split('## Starting layouts')[1]?.split(/^## /mu)[0] ?? '')
  const three = ['a', 'b', 'c']
  const layouts: readonly (readonly [string, CanonicalDefinition])[] = [
    [
      "[l.embed({ size: 16 }), l.conv({ taps: 3 }), l.dense({ size: 16, activation: 'relu' })]",
      {
        name: 'a',
        input: starter(16),
        net: [l.embed({ size: 16 }), l.conv({ taps: 3 }), l.dense({ size: 16, activation: 'relu' })],
        head: h.tag({ labels: three }),
        quant,
      },
    ],
    [
      "[l.embed({ size: 16 }), l.conv({ taps: 3 }), l.biScan({ size: 8 }), l.dense({ size: 16, activation: 'relu' })]",
      {
        name: 'a',
        input: starter(16),
        net: [
          l.embed({ size: 16 }),
          l.conv({ taps: 3 }),
          l.biScan({ size: 8 }),
          l.dense({ size: 16, activation: 'relu' }),
        ],
        head: h.tag({ labels: three }),
        quant,
      },
    ],
    [
      "[l.embed({ size: 12 }), l.conv({ taps: 3 }), l.dense({ size: 12, activation: 'relu' })]",
      {
        name: 'a',
        input: starter(12),
        net: [l.embed({ size: 12 }), l.conv({ taps: 3 }), l.dense({ size: 12, activation: 'relu' })],
        head: h.pooled({ labels: three }),
        quant,
      },
    ],
    [
      "[l.embed({ size: 12 }), l.conv({ taps: 3 }), l.biScan({ size: 8 }), l.dense({ size: 12, activation: 'relu' })]",
      {
        name: 'a',
        input: starter(12),
        net: [
          l.embed({ size: 12 }),
          l.conv({ taps: 3 }),
          l.biScan({ size: 8 }),
          l.dense({ size: 12, activation: 'relu' }),
        ],
        head: h.pooled({ labels: three }),
        quant,
      },
    ],
    [
      "[l.embed({ size: 16 }), l.biScan({ size: 8 }), l.dense({ size: 16, activation: 'tanh' })]",
      {
        name: 'a',
        input: starter(16),
        net: [l.embed({ size: 16 }), l.biScan({ size: 8 }), l.dense({ size: 16, activation: 'tanh' })],
        head: h.pooled({ outputs: 2 }),
        quant,
      },
    ],
    [
      "[l.embed({ size: 16 }), l.dense({ size: 16, activation: 'tanh' })]",
      {
        name: 'a',
        input: starter(12),
        net: [l.embed({ size: 16 }), l.dense({ size: 16, activation: 'tanh' })],
        head: h.retrieve({ size: 16 }),
        quant,
      },
    ],
  ]

  it('lists exactly the layouts this test plans', () => {
    expect(rows.slice(1).map((cells) => formulaOf(cells[2] ?? ''))).toEqual(layouts.map(([net]) => net))
  })

  it.each(layouts)('states the plan() cost of %s', (net, definition) => {
    const row = rows.find((cells) => formulaOf(cells[2] ?? '') === net) ?? []
    const modelPlan = plan(definition)
    const bytes = modelPlan.ops
      .flatMap((op) => op.tensors)
      .reduce((total, tensor) => total + Math.ceil((6 * tensor.length) / 8), 0)
    expect(Number(row[1])).toBe(modelPlan.maxTokens)
    expect(Number(row[4])).toBe(modelPlan.macsPerToken)
    expect(Number(row[5])).toBe(bytes)
  })

  it('states the five agent rules of SPEC.md section 12', () => {
    const rules = read('SPEC.md').split('Rules for agents')[1]?.split('##')[0] ?? ''
    const listed = [...rules.matchAll(/^- (.+)$/gmu)].map((match) => match[1] ?? '')
    expect(listed).toHaveLength(5)
    for (const rule of listed) expect(skill).toContain(`- ${rule}\n`)
  })
})

describe('docs/weights-format.md worked example', () => {
  const doc = read('docs/weights-format.md').split('## Worked example')[1] ?? ''
  const definition: CanonicalDefinition = {
    name: 'tiny',
    input: f.tokens({ max: 4, rows: [f.flag({ name: 'x' })] }),
    net: [l.embed({ size: 2 })],
    head: h.tag({ labels: ['a', 'b'] }),
    quant: int6({ qatFrom: 0.5 }),
  }
  const modelPlan = plan(definition)
  const weights = new Float32Array([0.5, -0.25, 0.1, -0.1, 1, -1, 0.5, 0, 0.2, -0.2])
  const bytes = encode(toWeightsFile(modelPlan, weights))

  it('shows the canonical JSON and its hash', () => {
    expect(doc).toContain(`\n${definitionJson(definition)}\n`)
    expect(doc).toContain(`hashes to \`${modelPlan.hash}\``)
    expect(doc).toContain(`${new TextEncoder().encode(definitionJson(definition)).length} bytes`)
  })

  it('shows the bytes encode() writes', () => {
    const lines: string[] = []
    for (let offset = 0; offset < bytes.length; offset += 16) {
      const row = [...bytes.subarray(offset, offset + 16)].map((byte) => byte.toString(16).padStart(2, '0'))
      lines.push(`${offset.toString(16).padStart(4, '0')}  ${row.join(' ')}`)
    }
    const dump = [...doc.matchAll(FENCE)].map((match) => match[1] ?? '').find((block) => block.startsWith('0000'))
    expect(dump).toBe(`${lines.join('\n')}\n`)
    expect(doc).toContain(`The whole file is ${bytes.length} bytes`)
  })
})

describe('SPEC.md section 6 feature table', () => {
  const section = read('SPEC.md').split('## 6. Workflow harness')[1]?.split('\n### ')[0] ?? ''
  const rows = section
    .split('\n')
    .filter((line) => line.startsWith('| ') && !line.startsWith('| Stage') && !line.startsWith('| ---'))
    .map((line) => line.split('|').map((cell) => cell.trim()))

  it('finds the rows', () => {
    expect(rows.length).toBeGreaterThan(20)
  })

  it('names, for every v1 row, test files that exist', () => {
    for (const [, stage, feature, version, proof = ''] of rows) {
      if (version !== 'v1') continue
      const files = [...proof.matchAll(/`([^`]+)`/gu)].map((match) => match[1] ?? '')
      expect(files.length, `${stage}: ${feature}`).toBeGreaterThan(0)
      for (const file of files) {
        const found = file.includes('*')
          ? readdirSync(join(repo, dirname(file))).some((name) => name.endsWith('.test.ts'))
          : existsSync(join(repo, file))
        expect(found, `${stage}: ${feature} names ${file}`).toBe(true)
      }
    }
  })
})

describe('one quick start and one docs index', () => {
  const readme = read('README.md')
  const skill = read('skills/gpu-engine/SKILL.md')
  const quickStart = readme.split(/^## Quick start$/mu)[1]?.split(/^## /mu)[0] ?? ''

  it('the quick start installs gpu-engine from npm, with no tarball step', () => {
    expect(quickStart).toContain('npx gpu-engine@latest new my-model --head tag')
    for (const doc of ['README.md', 'skills/gpu-engine/SKILL.md', 'docs/cli.md', 'llms.txt']) {
      const text = read(doc)
      expect(text, doc).toContain('npx gpu-engine@latest new')
      expect(text, doc).not.toMatch(/not on npm|first release|gpu-engine-[^\s]*\.tgz/u)
    }
  })

  it('shows the tag starter model file as `new` writes it', () => {
    const model = read('templates/tag/NEW_MODEL_NAME.model.ts').replaceAll('NEW_MODEL_NAME', 'my-model')
    expect(quickStart).toContain(`\`\`\`ts\n${model}\`\`\``)
  })

  it('runs every command `new` tells you to run next, in the same words', async () => {
    const lines: string[] = []
    const dir = mkdtempSync(join(tmpdir(), 'gpu-engine-quick-start-'))
    try {
      const code = await main(['new', 'my-model', '--head', 'tag', '--dir', dir], {
        cwd: repo,
        print: (line) => lines.push(line),
        printError: (line) => lines.push(line),
      })
      expect(code).toBe(0)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
    const steps = lines
      .filter((line) => line.trimStart().startsWith('npx '))
      .map((line) => line.trim().split('   (')[0])
    expect(steps.length).toBeGreaterThan(1)
    for (const step of steps) {
      expect(quickStart, step).toContain(step)
      expect(skill, step).toContain(step)
    }
  })

  it('llms.txt and the skill link every doc directly in docs/', () => {
    const library = markdownIn('docs').map((path) => path.slice('docs/'.length))
    expect(library).toEqual(expect.arrayContaining(['data.md', 'apps.md']))
    for (const doc of ['llms.txt', 'skills/gpu-engine/SKILL.md']) {
      const text = read(doc)
      expect(
        library.filter((file) => !text.includes(`docs/${file}`)),
        `${doc} misses`,
      ).toEqual([])
    }
  })

  it('the README links the site for the docs and has no docs index', () => {
    expect(readme).toContain('[gpu-engine.dev](https://gpu-engine.dev)')
    expect(readme).not.toMatch(/^## Docs$/mu)
  })

  it('package.json points its homepage at the site', () => {
    const manifest: unknown = JSON.parse(read('package.json'))
    expect(manifest).toMatchObject({ homepage: 'https://gpu-engine.dev' })
  })
})
