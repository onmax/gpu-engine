// Argument parsing and dispatch. Creates the one CommandContext per call and hands it to harness/<command>.ts.

import { resolve } from 'node:path'
import { engineError, formatDiagnostic, GpuEngineError } from '../errors.ts'
import { runBuild } from '../harness/build.ts'
import { runDoctor } from '../harness/doctor.ts'
import { runInspect } from '../harness/inspect.ts'
import { runLoop } from '../harness/loop.ts'
import { runParity } from '../harness/parity.ts'
import { runPromote } from '../harness/promote.ts'
import { engineVersion, runNew } from '../harness/scaffold.ts'
import type { Command, CommandContext, CommandName } from '../types.ts'

interface FlagSpec {
  /** Value placeholder for flags that take one; absent for boolean flags. */
  readonly value?: string
  readonly values?: readonly string[]
  readonly required?: boolean
  /** A flag this one needs: without it, this one would be ignored. */
  readonly needs?: string
  /** Flags this one cannot be combined with. */
  readonly excludes?: readonly string[]
  readonly help: string
}

interface CommandSpec {
  readonly run: Command
  readonly usage: string
  readonly summary: string
  /** Names of required positional arguments, in order. */
  readonly positionals: readonly string[]
  readonly flags: Readonly<Record<string, FlagSpec>>
}

const dirFlag: FlagSpec = { value: 'path', help: 'model package folder (default: the working directory)' }

const commands: Readonly<Record<CommandName, CommandSpec>> = {
  new: {
    run: runNew,
    usage: 'new <name> --head tag|pooled|retrieve [--dir <path>]',
    summary: 'scaffold a model package: model and eval files, decode, shipped entry, AGENTS.md, SPEC.md, skill, CI',
    positionals: ['name'],
    flags: {
      head: { value: 'kind', values: ['tag', 'pooled', 'retrieve'], required: true, help: 'head kind of the model' },
      dir: { value: 'path', help: 'folder to create the package in (default: the working directory)' },
    },
  },
  loop: {
    run: runLoop,
    usage:
      'loop [--log "<idea>"] [--status kept|dropped] [--regenerate train|dev|train,dev] [--fail [--set <name>]] [--mark kept|dropped] [--dir <path>]',
    summary: 'data, checks, train, dev table with baselines and oracle, gate; appends a try',
    positionals: [],
    flags: {
      log: { value: 'idea', help: 'what this try changes, written to tries.jsonl' },
      status: { value: 'status', values: ['kept', 'dropped'], help: 'mark the try as kept or dropped' },
      regenerate: {
        value: 'sets',
        help: 'rewrite train and/or dev from their generators and lock entries, never test',
      },
      fail: { excludes: ['log', 'status', 'regenerate'], help: 'list dev misses only' },
      set: { value: 'name', needs: 'fail', help: 'with --fail, one dev set' },
      mark: { value: 'status', values: ['kept', 'dropped'], help: 'train nothing; mark the last try kept or dropped' },
      dir: dirFlag,
    },
  },
  promote: {
    run: runPromote,
    usage: 'promote [--verify] [--seal [--key-out <path>]] [--scan] [--dir <path>]',
    summary: 'the only command that reads the test set: scores, gates and writes the promoted model',
    positionals: [],
    flags: {
      verify: {
        excludes: ['seal', 'key-out'],
        help: 'check the committed promotion without reading test data (the CI gate)',
      },
      seal: { help: 'encrypt the test set so only CI can read it (level 3)' },
      'key-out': {
        value: 'path',
        needs: 'seal',
        help: 'with --seal, where to write the key (default: outside the working tree)',
      },
      scan: {
        excludes: ['verify', 'seal', 'key-out'],
        help: 'scan the files the promote workflow commits for test inputs and repair them',
      },
      dir: dirFlag,
    },
  },
  parity: {
    run: runParity,
    usage: 'parity [--dir <path>]',
    summary: 'trainer = CPU = WGSL on dev and edge fixtures; writes parity.json',
    positionals: [],
    flags: { dir: dirFlag },
  },
  inspect: {
    run: runInspect,
    usage: 'inspect "<text>" [--dir <path>]',
    summary: 'tokens, feature rows, raw output, decoded result, backend and reason',
    positionals: ['text'],
    flags: { dir: dirFlag },
  },
  doctor: {
    run: runDoctor,
    usage: 'doctor [--dir <path>]',
    summary: 'every static check, each finding with its code, why and fix',
    positionals: [],
    flags: { dir: dirFlag },
  },
  build: {
    run: runBuild,
    usage: 'build [--dir <path>]',
    summary: 'dist/index.mjs, one module that imports nothing, and its types in dist/index.d.mts',
    positionals: [],
    flags: { dir: dirFlag },
  },
}

const commandNames: readonly CommandName[] = ['new', 'loop', 'promote', 'parity', 'inspect', 'doctor', 'build']

function isCommandName(name: string): name is CommandName {
  return Object.hasOwn(commands, name)
}

function mainHelp(): string {
  const width = Math.max(...commandNames.map((name) => name.length))
  const lines = commandNames.map((name) => `  ${name.padEnd(width)}  ${commands[name].summary}`)
  return [
    'Usage: gpu-engine <command> [arguments]',
    '',
    'Commands:',
    ...lines,
    '',
    'Run `gpu-engine <command> --help` for its flags, and `gpu-engine --version` for the version.',
    'After a lone `--`, every argument is text, even one starting with `--`.',
  ].join('\n')
}

function commandHelp(name: CommandName): string {
  const spec = commands[name]
  const flags = Object.entries(spec.flags).map(([flag, { value, help }]) => {
    const left = value === undefined ? `--${flag}` : `--${flag} <${value}>`
    return `  ${left.padEnd(22)}  ${help}`
  })
  return [`Usage: gpu-engine ${spec.usage}`, '', spec.summary, '', 'Flags:', ...flags].join('\n')
}

/** An argument the parser reads as a flag: `--` and anything after it, or `-h`. */
function looksLikeFlag(arg: string): boolean {
  return arg.startsWith('--') || arg === '-h'
}

interface Parsed {
  readonly positionals: string[]
  readonly flags: Record<string, string | boolean>
  readonly help: boolean
}

function parseArguments(name: CommandName, args: readonly string[]): Parsed {
  const spec = commands[name]
  const positionals: string[] = []
  const flags: Record<string, string | boolean> = {}
  let help = false
  let rest = false
  for (let index = 0; index < args.length; index++) {
    const arg = args[index] ?? ''
    if (rest) {
      positionals.push(arg)
      continue
    }
    if (arg === '--') {
      rest = true
      continue
    }
    if (arg === '--help' || arg === '-h') {
      help = true
      continue
    }
    if (!arg.startsWith('--')) {
      positionals.push(arg)
      continue
    }
    const equals = arg.indexOf('=')
    const flag = equals === -1 ? arg.slice(2) : arg.slice(2, equals)
    const flagSpec = Object.hasOwn(spec.flags, flag) ? spec.flags[flag] : undefined
    if (flagSpec === undefined) throw engineError('CLI_FLAG_INVALID', `\`${name}\` has no flag --${flag}`)
    if (Object.hasOwn(flags, flag)) throw engineError('CLI_FLAG_INVALID', `--${flag} is given twice`)
    if (flagSpec.value === undefined) {
      if (equals !== -1) throw engineError('CLI_FLAG_INVALID', `--${flag} takes no value`)
      flags[flag] = true
      continue
    }
    let value: string | undefined
    if (equals === -1) {
      index++
      value = args[index]
      // `--log --fail` is two flags, not the idea `--fail`; `--log=--fail` names that value on purpose.
      if (value !== undefined && looksLikeFlag(value)) {
        throw engineError(
          'CLI_FLAG_INVALID',
          `--${flag} needs a value <${flagSpec.value}>, got the flag ${value}; write --${flag}=${value} for that text`,
        )
      }
    } else {
      value = arg.slice(equals + 1)
    }
    if (value === undefined) throw engineError('CLI_FLAG_INVALID', `--${flag} needs a value <${flagSpec.value}>`)
    if (flagSpec.values !== undefined && !flagSpec.values.includes(value)) {
      throw engineError('CLI_FLAG_INVALID', `--${flag} must be one of ${flagSpec.values.join(', ')}`)
    }
    flags[flag] = value
  }
  if (help) return { positionals, flags, help }
  for (const [flag, flagSpec] of Object.entries(spec.flags)) {
    const given = Object.hasOwn(flags, flag)
    if (flagSpec.required === true && !given) {
      throw engineError('CLI_FLAG_INVALID', `\`${name}\` needs --${flag} <${flagSpec.value ?? 'value'}>`)
    }
    if (!given) continue
    if (flagSpec.needs !== undefined && !Object.hasOwn(flags, flagSpec.needs)) {
      throw engineError('CLI_FLAG_INVALID', `--${flag} needs --${flagSpec.needs}`)
    }
    const other = flagSpec.excludes?.find((excluded) => Object.hasOwn(flags, excluded))
    if (other !== undefined) throw engineError('CLI_FLAG_INVALID', `--${flag} cannot be combined with --${other}`)
  }
  if (positionals.length < spec.positionals.length) {
    throw engineError('CLI_FLAG_INVALID', `\`${name}\` needs <${spec.positionals[positionals.length] ?? 'argument'}>`)
  }
  if (positionals.length > spec.positionals.length) {
    throw engineError(
      'CLI_FLAG_INVALID',
      `\`${name}\` takes ${spec.positionals.length} argument(s), got ${positionals.length}`,
    )
  }
  return { positionals, flags, help }
}

export interface CliIo {
  readonly cwd: string
  readonly print: (line: string) => void
  readonly printError: (line: string) => void
}

const processIo: CliIo = {
  cwd: process.cwd(),
  print: (line) => process.stdout.write(`${line}\n`),
  printError: (line) => process.stderr.write(`${line}\n`),
}

/** Runs one CLI call and resolves to its exit code. Prints diagnostics with code, why and fix. */
export async function main(argv: readonly string[], io: CliIo = processIo): Promise<number> {
  const [first, ...rest] = argv
  if (first === undefined) {
    io.printError(mainHelp())
    return 1
  }
  if (first === '--help' || first === '-h') {
    io.print(mainHelp())
    return 0
  }
  if (first === '--version' || first === '-v') {
    io.print(await engineVersion())
    return 0
  }
  try {
    if (!isCommandName(first)) throw engineError('CLI_COMMAND_UNKNOWN', `unknown command \`${first}\``)
    const parsed = parseArguments(first, rest)
    if (parsed.help) {
      io.print(commandHelp(first))
      return 0
    }
    const dir = typeof parsed.flags.dir === 'string' ? parsed.flags.dir : '.'
    const ctx: CommandContext = {
      command: first,
      dir: resolve(io.cwd, dir),
      positionals: parsed.positionals,
      flags: parsed.flags,
      print: io.print,
      printError: io.printError,
      ownsProcess: io === processIo,
    }
    return await commands[first].run(ctx)
  } catch (error) {
    if (error instanceof GpuEngineError) io.printError(formatDiagnostic(error.diagnostic))
    else io.printError(error instanceof Error ? error.message : String(error))
    return 1
  }
}
