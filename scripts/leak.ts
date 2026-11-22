// `pnpm leak`: fails when a tracked or untracked file names something that must stay out of this repository.
// The patterns are written with character classes so this file does not match itself.

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, statSync } from 'node:fs'

const banned = /ch[o]ices|viteh[u]b|vite-h[u]b|p[o]rtal|q[u]iver|j[e]v|types[a]fe/i
// The docs site's code and config import its tooling, so docs/ files that are not Markdown may name it. Its pages may not.
const tooling = /viteh[u]b|vite-h[u]b/gi
const isSiteCode = (file: string) => file.startsWith('docs/') && !file.endsWith('.md')
const isLockfile = (file: string) => /(^|\/)(pnpm-lock\.yaml|package-lock\.json)$/.test(file)

const listed = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard', '-z'], {
  encoding: 'utf8',
})
const files = listed.split('\0').filter((file) => file !== '' && !isLockfile(file))

let hits = 0
for (const file of files) {
  if (!existsSync(file) || !statSync(file).isFile()) continue
  const text = readFileSync(file, 'utf8')
  if (text.includes('\0')) continue
  for (const [index, line] of text.split('\n').entries()) {
    if (!banned.test(isSiteCode(file) ? line.replaceAll(tooling, '') : line)) continue
    hits++
    process.stdout.write(`${file}:${index + 1}: ${line.trim()}\n`)
  }
}

if (hits > 0) {
  process.stderr.write(`leak check: ${hits} line(s) name something banned in this repository\n`)
  process.exitCode = 1
}
