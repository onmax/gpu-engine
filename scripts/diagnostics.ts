// `pnpm docs:diagnostics`: writes docs/diagnostics.md from the full registry in src/errors.ts. `--check` writes nothing
// and exits 1 when the file differs. test/harness/doctor.test.ts runs the same comparison.

import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { diagnostics } from '../src/errors.ts'

export const DIAGNOSTICS_DOC = fileURLToPath(new URL('../docs/diagnostics.md', import.meta.url))

const prefixes: ReadonlyMap<string, string> = new Map([
  ['DEFINE', 'Definition, thrown by `defineModel` and `defineEval`'],
  ['WEIGHTS', 'Weights file'],
  ['RUN', 'Runtime, returned by `run`'],
  ['PROJECT', 'Loading a model package'],
  ['DATA', 'Data and the sealed test set'],
  ['TRAIN', 'Training, in `gpu-engine loop`'],
  ['BUDGET', 'Budgets'],
  ['GATE', 'Gate'],
  ['PROMOTE', 'Promote'],
  ['SEAL', 'Level 3 sealing'],
  ['VERIFY', '`promote --verify`'],
  ['PARITY', 'Parity'],
  ['SHIP', 'Ship checks'],
  ['BUILD', 'Build, `gpu-engine build`'],
  ['NEW', 'Scaffolding, `gpu-engine new`'],
  ['CLI', 'Command line'],
])

/** docs/diagnostics.md: every registered code with its why and fix, grouped by prefix in the order of `prefixes`, then in registry order. */
export function renderDiagnostics(): string {
  const lines = [
    '# Diagnostics',
    '',
    'Every code gpu-engine reports, with why it happens and how to fix it. Generated from `src/errors.ts`, which adds the harness codes to the run-time codes in `src/runtime-errors.ts`, by `pnpm docs:diagnostics`; do not edit by hand. `gpu-engine doctor` prints the same why and fix under each finding. Messages name files and counts, never examples.',
  ]
  const groups = new Map<string, string[]>([...prefixes.keys()].map((prefix) => [prefix, []]))
  for (const [code, { why, fix }] of Object.entries(diagnostics)) {
    const prefix = code.slice(0, code.indexOf('_'))
    const group = groups.get(prefix)
    if (group === undefined) throw new Error(`${code}: the prefix ${prefix} has no heading in scripts/diagnostics.ts`)
    group.push('', `### ${code}`, '', `Why: ${why}`, '', `Fix: ${fix}`)
  }
  for (const [prefix, heading] of prefixes) {
    const group = groups.get(prefix) ?? []
    if (group.length > 0) lines.push('', `## ${heading}`, ...group)
  }
  return `${lines.join('\n')}\n`
}

function current(): string | undefined {
  try {
    return readFileSync(DIAGNOSTICS_DOC, 'utf8')
  } catch {
    return undefined
  }
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const text = renderDiagnostics()
  if (process.argv.includes('--check')) {
    if (current() !== text) {
      process.stderr.write('docs/diagnostics.md differs from src/errors.ts; run `pnpm docs:diagnostics`\n')
      process.exitCode = 1
    }
  } else writeFileSync(DIAGNOSTICS_DOC, text)
}
