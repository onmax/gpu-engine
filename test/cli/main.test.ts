import { describe, expect, it } from 'vite-plus/test'
import { main } from '../../src/cli/main.ts'

async function cli(...argv: string[]) {
  const out: string[] = []
  const err: string[] = []
  const code = await main(argv, { cwd: '/work', print: (line) => out.push(line), printError: (line) => err.push(line) })
  return { code, out: out.join('\n'), err: err.join('\n') }
}

const commands = ['new', 'loop', 'promote', 'parity', 'inspect', 'doctor']

describe('gpu-engine --help', () => {
  it('lists the six commands and exits 0', async () => {
    const { code, out } = await cli('--help')
    expect(code).toBe(0)
    for (const command of commands) expect(out).toMatch(new RegExp(`^  ${command} `, 'm'))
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

describe('dispatch', () => {
  it.each([
    ['loop', '--log', 'hidden 12'],
    ['promote'],
    ['promote', '--verify'],
    ['parity'],
    ['inspect', 'some input'],
    ['doctor', '--dir=models/demo'],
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
  ])('%j reports CLI_FLAG_INVALID', async (argv, message) => {
    const { code, err } = await cli(...argv)
    expect(code).toBe(1)
    expect(err).toContain(`CLI_FLAG_INVALID: ${message}`)
  })
})
