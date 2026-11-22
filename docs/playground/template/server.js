// Typechecks the example whenever a file changes and serves what it found. node_modules/gpu-engine holds only type
// declarations, so nothing here runs the model, and nothing trains: the examples ship no data.
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import ts from 'typescript'

// The example's files: `<name>.model.ts`, `<name>.eval.ts` and `decode.ts`, whatever the example is called.
async function sources() {
  return (await readdir('.')).filter((file) => file.endsWith('.ts')).sort()
}

let state = { version: 0, status: 'checking', errors: [], files: [] }
let seen = ''
let program
let busy = false

// The docs page reads the same state from the container's file system, so it shows the result without the preview.
const stateFile = 'node_modules/.check/state.json'

function publish(next) {
  state = { ...next, version: state.version + 1 }
  return mkdir('node_modules/.check', { recursive: true }).then(() => writeFile(stateFile, JSON.stringify(state)))
}

// The same check as `tsc --noEmit -p .`, kept in this process so each run reuses the files of the last one.
function typecheck() {
  const host = { ...ts.sys, onUnRecoverableConfigFileDiagnostic: () => {} }
  const config = ts.getParsedCommandLineOfConfigFile('tsconfig.json', undefined, host)
  if (!config) return [{ file: 'tsconfig.json', line: 1, column: 1, code: 0, message: 'tsconfig.json cannot be read.' }]
  program = ts.createProgram({
    rootNames: config.fileNames,
    options: config.options,
    oldProgram: program,
    configFileParsingDiagnostics: config.errors,
  })
  return ts.getPreEmitDiagnostics(program).map((diagnostic) => {
    const message = ts.flattenDiagnosticMessageText(diagnostic.messageText, '\n')
    if (!diagnostic.file || diagnostic.start === undefined)
      return { file: '', line: 0, column: 0, code: diagnostic.code, message }
    const { line, character } = diagnostic.file.getLineAndCharacterOfPosition(diagnostic.start)
    return {
      file: diagnostic.file.fileName.replace(`${process.cwd()}/`, ''),
      line: line + 1,
      column: character + 1,
      code: diagnostic.code,
      message,
    }
  })
}

async function check() {
  if (busy) return
  busy = true
  try {
    const files = await sources()
    const watched = [...files, 'tsconfig.json']
    const contents =
      watched.join('\0') + (await Promise.all(watched.map((file) => readFile(file, 'utf8').catch(() => '')))).join('\0')
    if (contents === seen) return
    seen = contents
    const errors = typecheck()
    await publish({ status: errors.length > 0 ? 'errors' : 'ok', errors, files })
    console.log(
      errors.length > 0 ? `${errors.length} type ${errors.length === 1 ? 'error' : 'errors'}` : 'No type errors',
    )
  } catch (error) {
    await publish({
      status: 'errors',
      errors: [{ file: '', line: 0, column: 0, code: 0, message: String(error?.message ?? error) }],
      files: [],
    }).catch(() => {})
  } finally {
    busy = false
  }
}

const page = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gpu-engine check</title>
<style>
  :root { color-scheme: light dark; --muted: #6b7280; --bad: #dc2626; --ok: #16a34a; }
  body { margin: 0; padding: 20px; font: 14px/1.5 system-ui, sans-serif; }
  h1 { font-size: 16px; margin: 0 0 8px; }
  p { margin: 0 0 8px; }
  .muted { color: var(--muted); }
  .bad { color: var(--bad); }
  .ok { color: var(--ok); }
  code, pre { font: 13px/1.5 ui-monospace, monospace; }
  .error { margin: 0 0 10px; white-space: pre-wrap; }
</style>
</head>
<body>
<main id="out"><p class="muted">Checking types</p></main>
<script>
const escape = (value) => String(value).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c])
function ok(files) {
  return '<h1 class="ok">No type errors</h1><p class="muted">Checked ' + files.map((file) => '<code>' + escape(file) + '</code>').join(', ') + '.</p>'
}
function errors(list) {
  return '<h1 class="bad">' + list.length + ' ' + (list.length === 1 ? 'type error' : 'type errors') + '</h1>'
    + list.map((e) => '<pre class="error"><strong>' + escape(e.file ? e.file + (e.line ? ':' + e.line + ':' + e.column : '') : 'tsconfig') + '</strong>' + (e.code ? ' <span class="muted">TS' + e.code + '</span>' : '') + '\\n' + escape(e.message) + '</pre>').join('')
}
let version = -1
async function poll() {
  try {
    // A request through the preview relay can hang. A timeout keeps the polling alive.
    const state = await (await fetch('/state.json', { signal: AbortSignal.timeout(3000) })).json()
    if (state.version !== version) {
      version = state.version
      document.getElementById('out').innerHTML = state.status === 'checking' ? '<p class="muted">Checking types</p>' : state.status === 'ok' ? ok(state.files) : errors(state.errors)
    }
  } catch {}
  setTimeout(poll, 700)
}
poll()
</script>
</body>
</html>`

createServer((request, response) => {
  if (request.url?.startsWith('/state.json')) {
    response.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' })
    response.end(JSON.stringify(state))
    return
  }
  response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
  response.end(page)
}).listen(Number(process.env.PORT ?? 3000), () => console.log('Watching model, eval and decode files for type errors.'))

await check()
setInterval(check, 500)
