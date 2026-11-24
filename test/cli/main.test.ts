import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'

async function cli(...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: '/work', print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

const commands = ['new', 'loop', 'promote', 'parity', 'inspect', 'doctor', 'build']

describe('gpu-engine --help', () => {
  it('lists the seven commands and exits 0', async () => {
    const { code, out } = await cli('--help')
    expect(code).toBe(0)
    for (const command of commands) expect(out).toMatch(new RegExp(`^  ${command} `, 'm'))
  })

  it('the llms.txt status names every CLI command, their count, and only flags each command has', async () => {
    const config = readFileSync(new URL('../../docs/nuxt.config.ts', import.meta.url), 'utf8')
    const counts = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
    const { out } = await cli('--help')
    const listed = [...out.matchAll(/^ {2}(\S+) {2}/gm)].map((match) => match[1] ?? '')
    const clause = config.match(/all (\w+) CLI commands \(([^)]*)\)/)
    expect(clause, 'nuxt.config.ts status has no "all <n> CLI commands (...)" clause').not.toBeNull()
    const [, count = '', list = ''] = clause ?? []
    expect(count).toBe(counts[listed.length])

    const entries = list.split(/, (?=[a-z])/)
    const names = entries.map((entry) => entry.split(' ')[0] ?? '')
    expect(names.toSorted()).toEqual(listed.toSorted())

    for (const entry of entries) {
      const command = entry.split(' ')[0] ?? ''
      const { out: usage } = await cli(command, '--help')
      const missing = (entry.match(/--[a-z-]+/g) ?? []).filter((flag) => !usage.includes(flag))
      expect(missing, `flags the status gives ${command}`).toEqual([])
    }
  })

  it('prints the help to stderr and exits 1 with no command', async () => {
    const { code, err } = await cli()
    expect(code).toBe(1)
    expect(err).toContain('Commands:')
  })

  it.each(commands)('prints the usage of %s', async (command) => {
    const { code, out } = await cli(command, '--help')
    expect(code).toBe(0)
    expect(out).toContain(`Usage: gpu-engine ${command}`)
  })
})

describe('gpu-engine --version', () => {
  it.each(['--version', '-v'])('%s prints the package version and exits 0', async (flag) => {
    const manifest: { readonly version: string } = JSON.parse(
      readFileSync(new URL('../../package.json', import.meta.url), 'utf8'),
    )
    const { code, out } = await cli(flag)
    expect(code).toBe(0)
    expect(out).toBe(manifest.version)
  })
})

describe('--', () => {
  it('ends the flags, so inspect takes text that starts with --', async () => {
    const { code, out, err } = await cli('inspect', '--', '--help me')
    expect(out).toBe('')
    expect(code).toBe(1)
    expect(err).toMatch(/^PROJECT_FILE_MISSING: /)
  })

  it('still counts the positionals after it', async () => {
    const { code, err } = await cli('inspect', '--', 'a', '--b')
    expect(code).toBe(1)
    expect(err).toContain('CLI_FLAG_INVALID: `inspect` takes 1 argument(s), got 2')
  })
})

describe('dispatch', () => {
  it.each([
    ['loop', '--log', 'hidden 12'],
    ['promote'],
    ['promote', '--verify'],
    ['parity'],
    ['inspect', 'some input'],
    ['doctor', '--dir=models/demo'],
    ['loop', '--log=--fail'],
    ['inspect', '-3 pens'],
  ])('runs %j in the package folder, which reports PROJECT_FILE_MISSING without a model file', async (...argv) => {
    const { code, err } = await cli(...argv)
    expect(code).toBe(1)
    expect(err).toMatch(/^PROJECT_FILE_MISSING: /)
  })

  it('reports CLI_COMMAND_UNKNOWN', async () => {
    const { code, err } = await cli('train')
    expect(code).toBe(1)
    expect(err).toMatch(/^CLI_COMMAND_UNKNOWN: unknown command `train`/)
  })

  it.each([
    [['loop', '--seed', '3'], '`loop` has no flag --seed'],
    [['loop', '--log'], '--log needs a value'],
    [['loop', '--status', 'maybe'], '--status must be one of kept, dropped'],
    [['promote', '--verify=yes'], '--verify takes no value'],
    [['new', 'demo'], '`new` needs --head'],
    [['new', '--head', 'tag'], '`new` needs <name>'],
    [['inspect', 'a', 'b'], '`inspect` takes 1 argument(s), got 2'],
    [['promote', '--verify', '--seal'], '--verify cannot be combined with --seal'],
    [['promote', '--seal', '--verify'], '--verify cannot be combined with --seal'],
    [['promote', '--verify', '--key-out', '/k'], '--verify cannot be combined with --key-out'],
    [['promote', '--key-out', '/k'], '--key-out needs --seal'],
    [['loop', '--set', 'main'], '--set needs --fail'],
    [['loop', '--fail', '--log', 'x'], '--fail cannot be combined with --log'],
    [['loop', '--fail', '--status', 'kept'], '--fail cannot be combined with --status'],
    [['loop', '--log', 'a', '--log', 'b'], '--log is given twice'],
    [['promote', '--verify', '--verify'], '--verify is given twice'],
    [['loop', '--log', '--fail'], '--log needs a value <idea>, got the flag --fail'],
    [['loop', '--log', '-h'], '--log needs a value <idea>, got the flag -h'],
    [['new', 'demo', '--head', '--dir'], '--head needs a value <kind>, got the flag --dir'],
  ])('%j reports CLI_FLAG_INVALID', async (argv, message) => {
    const { code, err } = await cli(...argv)
    expect(code).toBe(1)
    expect(err).toContain(`CLI_FLAG_INVALID: ${message}`)
  })
})
