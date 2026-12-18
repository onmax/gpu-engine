// `node serve.ts [--port 4870] [--out dist/result.json]`: serves this folder on 127.0.0.1, a secure context, so the
// browser exposes `navigator.gpu`, and cross-origin isolated, so its clock is fine enough to time one run. A POST of the page's JSON to /result (the page sends it when its URL has `?report`) is
// written to the --out file and printed, so an agent can read back a run in a browser it does not script.
import { readFile, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { extname, join, normalize, sep } from 'node:path'
import { parseArgs } from 'node:util'

const { values } = parseArgs({
  options: {
    port: { type: 'string', default: '4870' },
    out: { type: 'string', default: join(import.meta.dirname, 'dist/result.json') },
  },
})
const root = import.meta.dirname
const types: ReadonlyMap<string, string> = new Map([
  ['.html', 'text/html; charset=utf-8'],
  ['.mjs', 'text/javascript; charset=utf-8'],
  ['.json', 'application/json'],
])
const MAX_BODY = 5_000_000

/** Writes the page's JSON to the --out file and prints it. Returns the HTTP status. */
async function saveResult(body: string): Promise<number> {
  let text: string
  try {
    text = `${JSON.stringify(JSON.parse(body), null, 2)}\n`
  } catch {
    return 400
  }
  await writeFile(values.out, text)
  console.log(`result: wrote ${values.out}`)
  console.log(text)
  return 204
}

const server = createServer((request, response) => {
  const url = new URL(request.url ?? '/', 'http://127.0.0.1')
  if (request.method === 'POST' && url.pathname === '/result') {
    const chunks: Buffer[] = []
    let size = 0
    request.on('data', (chunk: Buffer) => {
      size += chunk.length
      if (size > MAX_BODY) request.destroy()
      else chunks.push(chunk)
    })
    request.on('end', () => {
      saveResult(Buffer.concat(chunks).toString('utf8')).then(
        (status) => response.writeHead(status).end(),
        (error: unknown) => response.writeHead(500).end(String(error)),
      )
    })
    return
  }
  const path = normalize(url.pathname === '/' ? '/index.html' : url.pathname)
  const file = join(root, path)
  const type = types.get(extname(file))
  if (!file.startsWith(root + sep) || type === undefined || request.method !== 'GET') {
    response.writeHead(404).end()
    return
  }
  readFile(file).then(
    (data) =>
      response
        .writeHead(200, {
          'content-type': type,
          'cache-control': 'no-store',
          // Cross-origin isolation: the browser's clock then ticks in microseconds instead of 0.1 ms.
          'cross-origin-opener-policy': 'same-origin',
          'cross-origin-embedder-policy': 'require-corp',
        })
        .end(data),
    () => response.writeHead(404).end(),
  )
})

server.listen(Number(values.port), '127.0.0.1', () => {
  console.log(`serving http://127.0.0.1:${values.port}/ (pid ${process.pid})`)
})
