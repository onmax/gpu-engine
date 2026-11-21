// `pnpm leak`: fails when a tracked or untracked file names something that must stay out of this repository.
// The patterns are written with character classes so this file does not match itself.

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const banned = /ch[o]ices|viteh[u]b|vite-h[u]b|p[o]rtal|q[u]iver|j[e]v|types[a]fe/i
const skipped = new Set(['pnpm-lock.yaml'])

/**
 * Runs of 120 or more base64 characters, such as the promoted weights in a model's `src/weights.ts`. Their letters are
 * random, so a short banned name turns up in them by chance (three letters do about once per 10 KB); they are left out.
 */
const base64Run = /[A-Za-z0-9+/]{120,}={0,2}/g

/** The 1-based numbers of the lines of `text` that name something banned, base64 runs left out. */
export function bannedLines(text: string): number[] {
  return text.split('\n').flatMap((line, index) => (banned.test(line.replaceAll(base64Run, '')) ? [index + 1] : []))
}

function main(): void {
  const listed = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard', '-z'], {
    encoding: 'utf8',
  })
  const files = listed.split('\0').filter((file) => file !== '' && !skipped.has(file))

  let hits = 0
  for (const file of files) {
    if (!existsSync(file) || !statSync(file).isFile()) continue
    const text = readFileSync(file, 'utf8')
    if (text.includes('\0')) continue
    const lines = text.split('\n')
    for (const number of bannedLines(text)) {
      hits++
      process.stdout.write(`${file}:${number}: ${lines[number - 1]?.trim() ?? ''}\n`)
    }
  }

  if (hits > 0) {
    process.stderr.write(`leak check: ${hits} line(s) name something banned in this repository\n`)
    process.exitCode = 1
  }
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main()
