// `pnpm milestones [--require M1,M2,...]`: one end-to-end check per milestone (SPEC.md section 15).
// Builds first, then drives the built CLI and inline scripts the way a user would. Prints one line per milestone
// with the first failing assertion. Exits 1 only when a milestone named in `--require` fails.

import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'
import { runtimeSpecifiers } from './runtime-imports.ts'

const milestones = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6'] as const
type Milestone = (typeof milestones)[number]

const repo = resolve(import.meta.dirname, '..')
const cli = join(repo, 'dist/cli.mjs')
const layerKinds = ['embed', 'conv', 'biscan', 'dense']
const headKinds = ['tag', 'pooled', 'retrieve']

class Failure extends Error {}

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Failure(message)
}

interface Ran {
  readonly status: number | null
  readonly stdout: string
  /** stdout then stderr. */
  readonly output: string
  readonly ms: number
  readonly timedOut: boolean
}

function run(
  command: string,
  args: readonly string[],
  cwd: string,
  timeoutMs: number,
  env: NodeJS.ProcessEnv = {},
): Ran {
  const started = performance.now()
  const result = spawnSync(command, args, {
    cwd,
    env: { ...process.env, ...env },
    encoding: 'utf8',
    timeout: timeoutMs,
    maxBuffer: 64 * 1024 * 1024,
  })
  const output = `${result.stdout ?? ''}${result.stderr ?? ''}`
  const timedOut = result.error !== undefined && 'code' in result.error && result.error.code === 'ETIMEDOUT'
  return { status: result.status, stdout: result.stdout ?? '', output, ms: performance.now() - started, timedOut }
}

function lastLines(text: string): string {
  const lines = text.trim().split('\n')
  return lines.slice(-3).join(' | ')
}

function expectExit(ran: Ran, code: number, what: string): void {
  if (ran.timedOut) throw new Failure(`${what} timed out after ${Math.round(ran.ms)} ms`)
  check(ran.status === code, `${what} exited ${ran.status}, expected ${code}: ${lastLines(ran.output)}`)
}

const temps: string[] = []

function tempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), `gpu-engine-${prefix}-`))
  temps.push(dir)
  return dir
}

/** Makes `import 'gpu-engine'` in `dir` resolve to this repository's built package. */
function linkPackage(dir: string): void {
  mkdirSync(join(dir, 'node_modules'), { recursive: true })
  symlinkSync(repo, join(dir, 'node_modules', 'gpu-engine'), 'dir')
}

function parseJson(text: string): unknown {
  return JSON.parse(text)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** The value at `path` inside parsed JSON, or `undefined`. */
function at(value: unknown, ...path: string[]): unknown {
  let current = value
  for (const key of path) current = isRecord(current) ? current[key] : undefined
  return current
}

function readText(path: string): string {
  return readFileSync(path, 'utf8')
}

function jsonLines(path: string): unknown[] {
  if (!existsSync(path)) return []
  return readText(path)
    .split('\n')
    .filter((line) => line.trim() !== '')
    .map(parseJson)
}

function deepKeys(value: unknown): string[] {
  if (Array.isArray(value)) return value.flatMap(deepKeys)
  if (typeof value !== 'object' || value === null) return []
  return Object.entries(value).flatMap(([key, child]) => [key, ...deepKeys(child)])
}

/** Text of SPEC.md section `n`, from its `## n.` heading to the next `## ` heading. */
function specSection(n: number): string {
  const lines = readText(join(repo, 'SPEC.md')).split('\n')
  const start = lines.findIndex((line) => line.startsWith(`## ${n}.`))
  if (start === -1) return ''
  const end = lines.findIndex((line, index) => index > start && line.startsWith('## '))
  return lines.slice(start, end === -1 ? undefined : end).join('\n')
}

function exampleDirsWithReport(): string[] {
  const examples = join(repo, 'examples')
  if (!existsSync(examples)) return []
  return readdirSync(examples, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && existsSync(join(examples, entry.name, 'report.json')))
    .map((entry) => join(examples, entry.name))
}

/**
 * A copy of `example` in a temp folder, so commands that append to reads.jsonl or rewrite parity.json leave the
 * working tree alone. Its node_modules links to the example's own, which `pnpm install` created.
 */
function exampleCopy(example: string): string {
  const modules = join(example, 'node_modules')
  check(existsSync(modules), `${example}/node_modules is missing: run pnpm install`)
  const copy = join(tempDir('example'), basename(example))
  cpSync(example, copy, { recursive: true, filter: (source) => source !== modules })
  symlinkSync(realpathSync(modules), join(copy, 'node_modules'), 'dir')
  return copy
}

/** `git status` of examples/ with a hash of every changed file, so a run that changes a dirty file still shows. */
function examplesState(): string {
  const status = run('git', ['status', '--porcelain', '--untracked-files=all', '--', 'examples'], repo, 60_000)
  expectExit(status, 0, 'git status examples')
  return status.stdout
    .split('\n')
    .filter((line) => line !== '')
    .map((line) => {
      const path = join(repo, line.slice(3))
      const hash = existsSync(path) ? createHash('sha256').update(readFileSync(path)).digest('hex') : 'deleted'
      return `${line} ${hash}`
    })
    .join('\n')
}

/** Every `ERROR_CODE` SPEC.md section 7 names that docs/diagnostics.md documents. */
function sectionSevenCodes(): string[] {
  const documented = readText(join(repo, 'docs/diagnostics.md'))
  const named = new Set(specSection(7).match(/\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b/g) ?? [])
  return [...named].filter((code) => new RegExp(`^#+ ${code}\\s*$`, 'm').test(documented))
}

function vitest(args: readonly string[], timeoutMs: number, env: NodeJS.ProcessEnv = {}): Ran {
  return run('pnpm', ['exec', 'vp', 'test', 'run', ...args], repo, timeoutMs, env)
}

// The M1 inline script: a synthetic tag task where the label depends on the previous token.
const m1Script = `
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
const { defineModel, features: f, heads: h, layers: l, int6, loadModel } = await import(process.env.M1_INDEX)
const { train, encode, decode, toWeightsFile } = await import(process.env.M1_HARNESS)
let state = 12345
const random = () => ((state = (Math.imul(state, 1103515245) + 12345) >>> 0) / 4294967296)
const words = ['red', 'blue', 'cat', 'dog', 'sun', 'moon', 'tree', 'rock', 'fish', 'bird', 'road', 'lamp']
function example() {
  const tokens = []
  const labels = []
  const count = 4 + Math.floor(random() * 8)
  for (let index = 0; index < count; index++) {
    const word = random() < 0.3 ? 'the' : words[Math.floor(random() * words.length)]
    tokens.push(word)
    labels.push(word === 'the' ? 'det' : tokens[index - 1] === 'the' ? 'object' : 'none')
  }
  return { input: tokens.join(' '), gold: labels }
}
const trainSet = Array.from({ length: 400 }, example)
const devSet = Array.from({ length: 100 }, example)
const heldOut = Array.from({ length: 200 }, example)
const definition = defineModel({
  name: 'milestone-tag',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 64, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.conv({ taps: 3 }), l.dense({ size: 16, activation: 'relu' })],
  head: h.tag({ labels: ['det', 'object', 'none'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 20000, macsPerToken: 5000 },
})
const result = await train(definition, { train: trainSet, dev: devSet }, {
  seeds: [1], epochs: 40, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 60,
})
const path = join(process.env.M1_TMP, 'model.bin')
writeFileSync(path, encode(toWeightsFile(result.plan, result.weights)))
const bytes = new Uint8Array(readFileSync(path))
const model = await loadModel(bytes, { backend: 'cpu' })
let right = 0
let total = 0
for (const { input, gold } of heldOut) {
  const [error, tags] = await model.run(input)
  if (error) throw new Error(error.code + ': ' + error.message)
  gold.forEach((label, index) => { total++; if (tags[index] === label) right++ })
}
const again = encode(decode(bytes))
const roundTrip = again.length === bytes.length && again.every((byte, index) => byte === bytes[index])
console.log(JSON.stringify({ accuracy: right / total, roundTrip }))
`

function m1(): void {
  for (const kind of [...layerKinds, ...headKinds]) {
    check(
      existsSync(join(repo, 'test/layers', `${kind}.gradient.test.ts`)),
      `test/layers/${kind}.gradient.test.ts is missing`,
    )
  }
  check(/^#{3,6} Byte layout\s*$/m.test(specSection(5)), 'SPEC.md section 5 has no `Byte layout` heading')
  expectExit(
    vitest(['test/layers', 'test/kit', 'test/train'], 600_000),
    0,
    'vp test run test/layers test/kit test/train',
  )
  const dir = tempDir('m1')
  const ran = run('node', ['--input-type=module', '-e', m1Script], dir, 300_000, {
    M1_INDEX: pathToFileURL(join(repo, 'dist/index.mjs')).href,
    M1_HARNESS: pathToFileURL(join(repo, 'dist/harness.mjs')).href,
    M1_TMP: dir,
  })
  expectExit(ran, 0, 'the M1 train, encode, load and run script')
  const result = parseJson(ran.output.trim().split('\n').at(-1) ?? '{}')
  const accuracy = at(result, 'accuracy')
  check(typeof accuracy === 'number' && accuracy >= 0.9, `held-out accuracy ${String(accuracy)}, expected >= 0.9`)
  check(at(result, 'roundTrip') === true, 'encode(decode(bytes)) is not byte-identical')
}

/** Changes one letter of the first dev file so its JSON stays valid and its hash moves. */
function tamperDevFile(project: string): string {
  const devDir = join(project, 'data/dev')
  const file = readdirSync(devDir)
    .filter((name) => name.endsWith('.jsonl'))
    .toSorted()[0]
  check(file !== undefined, 'the fixture has no data/dev/*.jsonl file')
  const path = join(devDir, file)
  const bytes = readFileSync(path)
  const index = bytes.findLastIndex((byte) => byte >= 0x61 && byte < 0x7a)
  check(index !== -1, `data/dev/${file} has no letter to change`)
  bytes[index] = (bytes[index] ?? 0x61) + 1
  writeFileSync(path, bytes)
  return `data/dev/${file}`
}

function m2(): void {
  const fixture = join(repo, 'test/fixtures/project-tag')
  check(existsSync(fixture), 'test/fixtures/project-tag is missing')
  const project = join(tempDir('m2'), 'project')
  cpSync(fixture, project, { recursive: true })
  linkPackage(project)
  const triesPath = join(project, 'tries.jsonl')
  const before = jsonLines(triesPath).length
  const loop = run('node', [cli, 'loop', '--log', 'check'], project, 90_000)
  expectExit(loop, 0, 'gpu-engine loop --log "check"')
  check(loop.ms < 60_000, `gpu-engine loop took ${Math.round(loop.ms)} ms, expected under 60000`)
  const tries = jsonLines(triesPath)
  check(tries.length === before + 1, `tries.jsonl went from ${before} to ${tries.length} rows, expected one more`)
  const testKeys = deepKeys(tries.at(-1)).filter((key) => /test/i.test(key))
  check(testKeys.length === 0, `the new tries row has keys matching /test/i: ${testKeys.join(', ')}`)
  expectExit(run('node', [cli, 'promote'], project, 300_000), 0, 'gpu-engine promote')
  for (const file of ['report.json', 'MODEL_CARD.md', 'RESULTS.md']) {
    check(existsSync(join(project, file)), `gpu-engine promote did not write ${file}`)
  }
  const reads = jsonLines(join(project, 'reads.jsonl')).filter((row) => at(row, 'kind') === 'examples')
  check(reads.length === 1, `reads.jsonl has ${reads.length} examples lines, expected 1`)
  expectExit(run('node', [cli, 'promote', '--verify'], project, 300_000), 0, 'gpu-engine promote --verify')
  const tampered = tamperDevFile(project)
  const verify = run('node', [cli, 'promote', '--verify'], project, 300_000)
  expectExit(verify, 1, `gpu-engine promote --verify after changing ${tampered}`)
  check(
    verify.output.includes('DATA_HASH_CHANGED'),
    `promote --verify after changing ${tampered} did not report DATA_HASH_CHANGED`,
  )
  const report = join(tempDir('m2-vitest'), 'harness.json')
  expectExit(
    vitest(['test/harness', '--reporter=json', `--outputFile=${report}`], 600_000),
    0,
    'vp test run test/harness',
  )
  const files = at(parseJson(readText(report)), 'testResults')
  const names = (Array.isArray(files) ? files : [])
    .flatMap((file) => {
      const tests = at(file, 'assertionResults')
      return Array.isArray(tests) ? tests : []
    })
    .map((test) => {
      const name = at(test, 'fullName')
      return typeof name === 'string' ? name : ''
    })
    .join('\n')
  const codes = sectionSevenCodes()
  for (const code of ['DATA_SET_MISSING', 'DATA_VOCAB_SHARED', 'DATA_TEST_PRINTED', 'SEAL_LOCK_INVALID']) {
    check(codes.includes(code), `SPEC.md section 7 does not name ${code} as a documented diagnostic`)
  }
  for (const needle of [...codes, 'only promote reads the test set']) {
    check(names.toLowerCase().includes(needle.toLowerCase()), `no test name in test/harness mentions "${needle}"`)
  }
}

function m3(): void {
  for (const kind of [...layerKinds, ...headKinds]) {
    check(existsSync(join(repo, 'test/gpu', `${kind}.test.ts`)), `test/gpu/${kind}.test.ts is missing`)
  }
  const ci = readText(join(repo, '.github/workflows/ci.yml'))
  for (const needle of ['mesa-vulkan-drivers', 'test:gpu', 'parity']) {
    check(ci.includes(needle), `.github/workflows/ci.yml does not mention ${needle}`)
  }
  expectExit(run('pnpm', ['test:gpu'], repo, 600_000), 0, 'pnpm test:gpu')
  const examples = exampleDirsWithReport()
  check(examples.includes(join(repo, 'examples/tag')), 'examples/tag has no report.json')
  for (const example of examples) {
    const copy = exampleCopy(example)
    expectExit(run('node', [cli, 'parity'], copy, 300_000), 0, `gpu-engine parity in a copy of ${example}`)
    const parityPath = join(copy, 'parity.json')
    check(existsSync(parityPath), `gpu-engine parity did not write ${parityPath}`)
    const adapter = at(parseJson(readText(parityPath)), 'adapter')
    check(typeof adapter === 'string' && adapter !== '', `${parityPath} does not name the adapter`)
  }
}

/** What the packed runtime entry loads outside its own chunks: every import of `dist/index.mjs` and the chunks it reaches. */
function runtimeImportsOutside(dist: string): string[] {
  const seen = new Set<string>()
  const outside: string[] = []
  const stack = [join(dist, 'index.mjs')]
  for (let file = stack.pop(); file !== undefined; file = stack.pop()) {
    if (seen.has(file)) continue
    seen.add(file)
    for (const specifier of runtimeSpecifiers(file, readText(file))) {
      const target = resolve(dirname(file), specifier)
      if (specifier.startsWith('./') && target.startsWith(dist + sep) && existsSync(target)) stack.push(target)
      else outside.push(specifier)
    }
  }
  return outside
}

function m4(): void {
  const work = tempDir('m4')
  const packDir = tempDir('m4-pack')
  const pack = run('pnpm', ['pack', '--pack-destination', packDir, '--json'], repo, 300_000)
  expectExit(pack, 0, 'pnpm pack')
  const packed = parseJson(pack.stdout.slice(pack.stdout.search(/^\{$/m)))
  const listed = at(packed, 'files')
  const files = new Set((Array.isArray(listed) ? listed : []).map((file) => String(at(file, 'path'))))
  const shipped = ['llms.txt', 'docs/layers.md', 'dist/cli.mjs', 'THIRD_PARTY_NOTICES.md']
  for (const file of shipped) {
    check(files.has(file), `the pnpm pack file list has no ${file}`)
  }
  // The private flag is a release decision (SPEC.md section 15), so M4 checks only that nothing is a dependency of
  // the runtime entry, below.
  const filename = at(packed, 'filename')
  check(typeof filename === 'string', 'pnpm pack did not report the tarball name')
  const tarball = resolve(packDir, filename)
  expectExit(run('tar', ['-xzf', tarball, '-C', packDir], packDir, 60_000), 0, 'unpacking the tarball')
  // Every shipped model bundles the runtime entry, so it may load nothing but its own chunks (SPEC.md section 11).
  const outside = runtimeImportsOutside(join(packDir, 'package/dist'))
  check(outside.length === 0, `the packed dist/index.mjs imports ${outside.join(', ')}`)
  // `new` runs from the installed tarball, so the scaffold proves the templates are in the package. The CLI needs the
  // package's dependencies, so it runs from an install, not from the unpacked folder.
  const runner = tempDir('m4-cli')
  writeFileSync(join(runner, 'package.json'), '{ "private": true }\n')
  expectExit(run('pnpm', ['add', tarball], runner, 600_000), 0, 'installing the packed gpu-engine to run `new`')
  const packedCli = join(runner, 'node_modules/gpu-engine/dist/cli.mjs')
  for (const head of headKinds) shipHead(head, packedCli, tarball, work)
}

/** Text of an error in `src/heads/retrieve.cpu.ts`, which minifying keeps and no other module has. */
const RETRIEVE_ONLY = 'expected a query of'

/**
 * Adds an export to the entry of a tag or pooled package that loads any weights, as its author may, and passes it a
 * retrieve model's weights: the error names what the package lacks.
 */
function loadRetrieveWeights(demo: string, installedCli: string): void {
  const name = basename(demo)
  const entry = join(demo, 'src/index.ts')
  const added = `
export async function codeOf(weights: Uint8Array): Promise<string | undefined> {
  const model = await loadModel(weights, { backend: 'cpu', table: [{ id: 'open', text: 'open a file' }] })
  const [error] = await model.run('open a file')
  return error?.code
}
`
  writeFileSync(entry, readText(entry) + added)
  expectExit(run('node', [installedCli, 'build'], demo, 300_000), 0, `gpu-engine build in ${name}/`)
  const weights = JSON.stringify(join(repo, 'examples/retrieve/weights/command-lookup.bin'))
  const source = `import { readFileSync } from 'node:fs'
import { codeOf } from './dist/index.mjs'
console.log(await codeOf(readFileSync(${weights})))
`
  const ran = run('node', ['--input-type=module', '--eval', source], demo, 120_000)
  expectExit(ran, 0, `loading retrieve weights through ${name}`)
  const code = ran.stdout.trim()
  check(code === 'RUN_HEAD_MISSING', `retrieve weights through ${name} returned ${code}, not RUN_HEAD_MISSING`)
}

/** Where a scaffolded retrieve package keeps its table in M4: a path other than the template's `data/table.jsonl`. */
const M4_TABLE = 'data/menu.jsonl'

/** The `{ id, text }` rows of a JSON Lines table. */
function tableRows(path: string): { readonly id: string; readonly text: string }[] {
  return jsonLines(path).map((row) => {
    const id = at(row, 'id')
    const text = at(row, 'text')
    check(typeof id === 'string' && typeof text === 'string', `${path} has a row without a string id and text`)
    return { id, text }
  })
}

/**
 * Moves a retrieve package's table to {@link M4_TABLE} and renames every row id, so a build that shipped the
 * template's table instead of the one the eval names would show in the ids the shipped module returns.
 */
function moveTable(demo: string, evalFile: string): void {
  const before = join(demo, 'data/table.jsonl')
  check(existsSync(before), 'the retrieve scaffold has no data/table.jsonl')
  const rows = tableRows(before).map((row) => JSON.stringify({ id: `menu-${row.id}`, text: row.text }))
  writeFileSync(join(demo, M4_TABLE), `${rows.join('\n')}\n`)
  rmSync(before)
  const source = readText(evalFile)
  check(source.includes("table: 'data/table.jsonl'"), `${basename(evalFile)} does not name data/table.jsonl`)
  writeFileSync(evalFile, source.replaceAll('data/table.jsonl', M4_TABLE))
}

/** Lines of `reads.jsonl` that count a read of the test set. */
function countedReads(demo: string): number {
  return jsonLines(join(demo, 'reads.jsonl')).filter((row) => at(row, 'kind') === 'examples').length
}

/**
 * A promote that fails a gate line needing no test row reads nothing: the size budget one byte below the candidate's
 * Brotli bytes (budgets are not part of the definition hash, so the candidate stays current). Then the real promote.
 */
function promoteAfterBudgetFailure(demo: string, engineCli: string, modelFile: string): void {
  const brotliBytes = at(parseJson(readText(join(demo, '.gpu-engine/candidate.json'))), 'brotliBytes')
  check(typeof brotliBytes === 'number', `${basename(demo)}/.gpu-engine/candidate.json has no brotliBytes`)
  const model = readText(modelFile)
  const budget = /(budgets:\s*\{\s*brotliBytes:\s*)[\d_]+/u
  check(budget.test(model), `${basename(modelFile)} has no budgets.brotliBytes to lower`)
  writeFileSync(
    modelFile,
    model.replace(budget, (_, start: string) => `${start}${brotliBytes - 1}`),
  )
  const over = run('node', [engineCli, 'promote'], demo, 300_000)
  expectExit(over, 1, `gpu-engine promote with budgets.brotliBytes ${brotliBytes - 1} in ${basename(demo)}/`)
  check(
    over.output.includes('BUDGET_BYTES_EXCEEDED'),
    `promote over the size budget did not report BUDGET_BYTES_EXCEEDED: ${lastLines(over.output)}`,
  )
  check(
    countedReads(demo) === 0 && !existsSync(join(demo, 'report.json')),
    `promote over the size budget in ${basename(demo)}/ counted a test read or wrote report.json`,
  )
  writeFileSync(modelFile, model)
  expectExit(run('node', [engineCli, 'promote'], demo, 300_000), 0, `gpu-engine promote in ${basename(demo)}/`)
  check(countedReads(demo) === 1, `promote in ${basename(demo)}/ left ${countedReads(demo)} counted reads, expected 1`)
}

/** The input of the first dev row: what M4 runs through the shipped module. Never a test row. */
function firstDevInput(demo: string): string {
  const dir = join(demo, 'data/dev')
  const file = readdirSync(dir)
    .filter((name) => name.endsWith('.jsonl'))
    .toSorted()[0]
  check(file !== undefined, `${basename(demo)}/data/dev has no .jsonl file`)
  const input = at(jsonLines(join(dir, file))[0], 'input')
  check(typeof input === 'string', `${basename(demo)}/data/dev/${file} has no first row with an input`)
  return input
}

/** What `gpu-engine inspect` decodes for `input`, as JSON. */
function inspectedResult(demo: string, engineCli: string, input: string): string {
  const inspect = run('node', [engineCli, 'inspect', '--', input], demo, 120_000)
  expectExit(inspect, 0, `gpu-engine inspect in ${basename(demo)}/`)
  const line = inspect.stdout.split('\n').find((text) => text.startsWith('decoded result: '))
  check(line !== undefined, `gpu-engine inspect in ${basename(demo)}/ printed no decoded result`)
  return JSON.stringify(parseJson(line.slice('decoded result: '.length)))
}

/** An app that imports the built package by name, typechecks against its declarations and runs one input. */
function consumerSource(name: string, input: string): string {
  return `import { load } from '${name}'
import type { Loaded, LoadOptions, Result } from '${name}'

const input = ${JSON.stringify(input)}
const options: LoadOptions = { backend: 'cpu' }
const model: Loaded = await load(options)
const [error, result] = await model.run(input)
if (error !== undefined) throw new Error(\`\${error.code}: \${error.message}\`)
const decoded: Result = result
const { backend, head } = model.inspect()
await model.destroy()
const [after] = await model.run(input)
console.log(JSON.stringify({ result: decoded, backend, head, afterDestroy: after?.code ?? null }))
`
}

/** A strict tsconfig with `skipLibCheck` off, for Node only (`lib` without DOM, Node's types) or for a browser. */
function consumerConfig(lib: readonly string[], types: readonly string[]): string {
  const compilerOptions = {
    target: 'es2023',
    lib,
    module: 'nodenext',
    moduleResolution: 'nodenext',
    strict: true,
    noUncheckedIndexedAccess: true,
    exactOptionalPropertyTypes: true,
    skipLibCheck: false,
    noEmit: true,
    types,
    typeRoots: [join(repo, 'node_modules/@types')],
  }
  return `${JSON.stringify({ compilerOptions, files: ['main.ts'] }, null, 2)}\n`
}

/**
 * One head through a package's whole life from the packed engine: `new`, install, `loop`, a promote that fails before
 * the read, `promote`, `npm run build`, `doctor` with the ship checks, `npm pack`, then a second app that installs the
 * packed model, typechecks strictly for Node and for the DOM, runs one dev input and destroys the model.
 */
function shipHead(head: string, packedCli: string, tarball: string, work: string): void {
  const name = `demo-${head}`
  expectExit(
    run('node', [packedCli, 'new', name, '--head', head], work, 120_000),
    0,
    `gpu-engine new ${name} --head ${head}`,
  )
  const demo = join(work, name)
  check(existsSync(demo), `gpu-engine new did not create ${name}/`)
  if (head === 'retrieve') moveTable(demo, join(demo, `${name}.eval.ts`))
  expectExit(
    run('pnpm', ['add', '--save-dev', tarball], demo, 600_000),
    0,
    `installing the packed gpu-engine in ${name}/`,
  )
  const installedCli = join(demo, 'node_modules/gpu-engine/dist/cli.mjs')
  expectExit(run('node', [installedCli, 'doctor'], demo, 120_000), 0, `gpu-engine doctor in ${name}/`)
  expectExit(run('node', [installedCli, 'loop', '--log', 'scaffold'], demo, 120_000), 0, `gpu-engine loop in ${name}/`)
  promoteAfterBudgetFailure(demo, installedCli, join(demo, `${name}.model.ts`))
  expectExit(run('npm', ['run', 'build'], demo, 300_000), 0, `npm run build in ${name}/`)
  expectExit(run('node', [installedCli, 'doctor'], demo, 120_000), 0, `gpu-engine doctor after the build in ${name}/`)
  const built = readText(join(demo, 'dist/index.mjs'))
  // The packed gpu-engine keeps the code only a retrieve head runs in one chunk, which the build leaves out of a
  // package with another head. Without that chunk, or under another name, every package would ship the code.
  const ranks = built.includes(RETRIEVE_ONLY)
  check(
    ranks === (head === 'retrieve'),
    `${name}/dist/index.mjs ${ranks ? 'holds' : 'lacks'} the code only a retrieve head runs ('${RETRIEVE_ONLY}')`,
  )
  let ids: readonly string[] = []
  if (head === 'retrieve') {
    const tablePath = join(demo, M4_TABLE)
    ids = tableRows(tablePath).map((row) => row.id)
    const recorded = at(parseJson(readText(join(demo, 'report.json'))), 'data', 'table', M4_TABLE, 'sha256')
    const hash = createHash('sha256').update(readFileSync(tablePath)).digest('hex')
    check(recorded === hash, `report.json records ${String(recorded)} for ${M4_TABLE}, the file hashes to ${hash}`)
    const unshipped = ids.filter((id) => !built.includes(id))
    check(unshipped.length === 0, `${name}/dist/index.mjs does not hold the ids ${unshipped.join(', ')} of ${M4_TABLE}`)
  }
  const packDir = tempDir('m4-model')
  const pack = run('npm', ['pack', '--pack-destination', packDir, '--json'], demo, 120_000)
  expectExit(pack, 0, `npm pack in ${name}/`)
  const report = parseJson(pack.stdout)
  const filename = at(Array.isArray(report) ? report[0] : undefined, 'filename')
  check(typeof filename === 'string', `npm pack in ${name}/ did not report the tarball name`)
  const app = tempDir('m4-app')
  writeFileSync(join(app, 'package.json'), '{ "private": true, "type": "module" }\n')
  expectExit(run('pnpm', ['add', join(packDir, filename)], app, 300_000), 0, `installing the packed ${name} in an app`)
  const input = firstDevInput(demo)
  writeFileSync(join(app, 'main.ts'), consumerSource(name, input))
  writeFileSync(join(app, 'tsconfig.node.json'), consumerConfig(['es2023'], ['node']))
  writeFileSync(join(app, 'tsconfig.dom.json'), consumerConfig(['es2023', 'dom'], []))
  const tsc = join(repo, 'node_modules/typescript/bin/tsc')
  for (const config of ['tsconfig.node.json', 'tsconfig.dom.json']) {
    expectExit(run('node', [tsc, '-p', config], app, 120_000), 0, `tsc -p ${config} in an app importing ${name}`)
  }
  const ran = run('node', ['main.ts'], app, 120_000)
  expectExit(ran, 0, `node main.ts in an app importing ${name}`)
  const output = parseJson(ran.stdout.trim().split('\n').at(-1) ?? '{}')
  check(at(output, 'backend') === 'cpu', `${name} ran on ${String(at(output, 'backend'))}, expected cpu`)
  check(at(output, 'head') === head, `${name} reports head ${String(at(output, 'head'))}, expected ${head}`)
  check(
    at(output, 'afterDestroy') === 'RUN_MODEL_DESTROYED',
    `a run of ${name} after destroy returned ${String(at(output, 'afterDestroy'))}, expected RUN_MODEL_DESTROYED`,
  )
  const result = JSON.stringify(at(output, 'result'))
  const expected = inspectedResult(demo, installedCli, input)
  check(
    result === expected,
    `${name} in an app decoded ${JSON.stringify(input)} as ${result}, gpu-engine inspect as ${expected}`,
  )
  if (head === 'retrieve') {
    check(ids.includes(String(at(output, 'result'))), `${name} returned ${result}, not an id of ${M4_TABLE}`)
  } else {
    loadRetrieveWeights(demo, installedCli)
  }
}

function checkExample(name: string): void {
  const example = join(repo, 'examples', name)
  const reportPath = join(example, 'report.json')
  check(existsSync(reportPath), `examples/${name}/report.json is missing`)
  const report = parseJson(readText(reportPath))
  for (const split of ['dev', 'test']) {
    const table = at(report, split)
    const complete = Object.values(isRecord(table) ? table : {}).some((row) => {
      const baselines = at(row, 'baselines')
      return (
        typeof at(row, 'model') === 'number' &&
        typeof at(row, 'oracle') === 'number' &&
        isRecord(baselines) &&
        Object.keys(baselines).length > 0
      )
    })
    check(complete, `examples/${name}/report.json has no ${split} row with model, a baseline and oracle`)
  }
  // The model beats every rule baseline on dev, the set the loop tuned against.
  const dev = at(report, 'dev')
  for (const [set, row] of Object.entries(isRecord(dev) ? dev : {})) {
    const model = at(row, 'model')
    const baselines = at(row, 'baselines')
    for (const [baseline, score] of Object.entries(isRecord(baselines) ? baselines : {})) {
      check(
        typeof model === 'number' && typeof score === 'number' && model > score,
        `examples/${name}/report.json dev ${set}: model ${String(model)} does not beat baseline ${baseline} ${String(score)}`,
      )
    }
  }
  const copy = exampleCopy(example)
  expectExit(
    run('node', [cli, 'promote', '--verify'], copy, 300_000),
    0,
    `gpu-engine promote --verify in a copy of examples/${name}`,
  )
  expectExit(run('node', [cli, 'parity'], copy, 300_000), 0, `gpu-engine parity in a copy of examples/${name}`)
}

function m5(): void {
  checkExample('pooled')
}

function m6(): void {
  checkExample('retrieve')
}

const checks: Readonly<Record<Milestone, () => void>> = { M1: m1, M2: m2, M3: m3, M4: m4, M5: m5, M6: m6 }

function isMilestone(name: string): name is Milestone {
  return milestones.some((milestone) => milestone === name)
}

function parseRequire(argv: readonly string[]): Milestone[] {
  const index = argv.findIndex((arg) => arg === '--require' || arg.startsWith('--require='))
  if (index === -1) return []
  const arg = argv[index] ?? ''
  const list = arg.startsWith('--require=') ? arg.slice('--require='.length) : (argv[index + 1] ?? '')
  const names = list
    .split(',')
    .map((name) => name.trim())
    .filter((name) => name !== '')
  const unknown = names.filter((name) => !isMilestone(name))
  if (unknown.length > 0) {
    process.stderr.write(`unknown milestone(s) in --require: ${unknown.join(', ')}\n`)
    process.exit(1)
  }
  return names.filter(isMilestone)
}

/** `--only M4,M5`: the milestones to run; the others print `skip`. Every milestone runs without it. */
function parseOnly(argv: readonly string[]): readonly Milestone[] {
  const index = argv.findIndex((arg) => arg === '--only' || arg.startsWith('--only='))
  if (index === -1) return milestones
  const arg = argv[index] ?? ''
  const names = (arg.startsWith('--only=') ? arg.slice('--only='.length) : (argv[index + 1] ?? ''))
    .split(',')
    .map((name) => name.trim())
  const unknown = names.filter((name) => !isMilestone(name))
  if (unknown.length > 0 || names.length === 0) {
    process.stderr.write(`unknown milestone(s) in --only: ${unknown.join(', ')}\n`)
    process.exit(1)
  }
  return names.filter(isMilestone)
}

const required = parseRequire(process.argv.slice(2))
const only = parseOnly(process.argv.slice(2))
const failed: Milestone[] = []

try {
  const build = run('pnpm', ['build'], repo, 600_000)
  const buildError = build.status === 0 ? undefined : `pnpm build exited ${build.status}: ${lastLines(build.output)}`
  for (const milestone of milestones) {
    if (!only.includes(milestone)) {
      process.stdout.write(`${milestone} skip\n`)
      continue
    }
    let error = buildError
    if (error === undefined) {
      try {
        // A milestone works on copies, so it leaves examples/ as it found it (reads.jsonl, parity.json).
        const before = examplesState()
        checks[milestone]()
        check(examplesState() === before, `${milestone} changed files under examples/: ${examplesState()}`)
      } catch (caught) {
        error = caught instanceof Error ? caught.message : String(caught)
      }
    }
    if (error === undefined) {
      process.stdout.write(`${milestone} pass\n`)
    } else {
      failed.push(milestone)
      process.stdout.write(`${milestone} FAIL ${error}\n`)
    }
  }
} finally {
  for (const dir of temps) rmSync(dir, { recursive: true, force: true })
}

// A required milestone that `--only` skipped counts as failed.
const requiredFailed = required.filter((milestone) => failed.includes(milestone) || !only.includes(milestone))
process.stdout.write(
  `${only.length - failed.length}/${milestones.length} milestones pass; required: ${required.length === 0 ? 'none' : required.join(',')}\n`,
)
if (requiredFailed.length > 0) {
  process.stderr.write(`required milestone(s) failed or skipped: ${requiredFailed.join(', ')}\n`)
  process.exitCode = 1
}
