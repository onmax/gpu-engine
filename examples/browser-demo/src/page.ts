// The page: runs the demo with `navigator.gpu`, renders the result, and exposes it as JSON (`window.result`, the Copy
// JSON button, and with `?report` a POST to /result that serve.ts writes to a file). The two packages resolve to the
// examples' built `dist/index.mjs`, which `node build.ts` writes with `gpu-engine build` before it bundles this page.
import * as retrievePackage from 'command-lookup'
import * as tagPackage from 'unit-phrases'
import { adapterText, modelAdapterText, runDemo } from './demo.ts'
import type { DemoResult, ModelReport, Timing } from './demo.ts'

declare global {
  interface Window {
    result?: DemoResult
  }
}

const ROUNDS = 5

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  text?: string,
  className?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (text !== undefined) node.textContent = text
  if (className !== undefined) node.className = className
  return node
}

function row(cells: readonly string[], header = false): HTMLTableRowElement {
  const tr = element('tr')
  for (const cell of cells) tr.append(element(header ? 'th' : 'td', cell))
  return tr
}

function table(head: readonly string[], body: readonly (readonly string[])[]): HTMLTableElement {
  const node = element('table')
  const thead = element('thead')
  thead.append(row(head, true))
  const tbody = element('tbody')
  for (const cells of body) tbody.append(row(cells))
  node.append(thead, tbody)
  return node
}

function show(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value)
}

function timingCells(name: string, timing: Timing | null): string[] {
  if (timing === null) return [name, 'not run', '', '', '']
  const failed = timing.failed === 0 ? '' : `, ${timing.failed} failed`
  return [
    name,
    `${timing.loadMs.toFixed(1)} ms`,
    `${timing.firstRunMs.toFixed(2)} ms`,
    timing.runs === 0 ? 'not timed' : `${timing.medianRunMs.toFixed(3)} ms`,
    `${timing.totalRunMs.toFixed(1)} ms over ${timing.runs} runs${failed}`,
  ]
}

function renderModel(model: ModelReport): HTMLElement {
  const section = element('section')
  const verdict = model.pass ? 'pass' : 'fail'
  section.append(element('h2', `${model.example} (${model.head}): ${verdict}`, verdict))
  const difference = model.maxDifference === null ? 'not compared' : model.maxDifference.toExponential(2)
  section.append(
    element(
      'p',
      `Largest logit difference ${difference} (tolerance ${model.tolerance.toExponential(0)})` +
        `${model.worstInput === null ? '' : ` on "${model.worstInput}"`}. Decoded results differ on ` +
        `${model.decodeDiffers} of ${model.inputs} inputs; head outputs differ on ${model.headDiffers}. ` +
        `Compared: ${model.compared}.`,
    ),
  )
  const adapters = modelAdapterText(model)
  if (adapters !== undefined) section.append(element('p', adapters))
  for (const error of model.errors) section.append(element('p', error, 'fail'))
  section.append(
    table(
      ['Backend', 'Load', 'First run', 'Median run', 'Total'],
      [timingCells('CPU', model.timings.cpu), timingCells('WebGPU', model.timings.webgpu)],
    ),
  )
  section.append(
    table(
      ['Input', 'CPU', 'WebGPU', 'Same', 'Logit difference'],
      model.rows.map((item) => [
        item.input,
        show(item.cpu),
        show(item.webgpu),
        item.sameDecoded && item.sameHead ? 'yes' : 'no',
        item.maxDifference === null ? '' : item.maxDifference.toExponential(2),
      ]),
    ),
  )
  return section
}

function render(result: DemoResult): void {
  const out = document.querySelector('#out')
  if (out === null) return
  const adapter = result.adapter
  out.replaceChildren(
    element('h2', result.pass ? 'Pass' : 'Fail', result.pass ? 'pass' : 'fail'),
    table(
      ['', ''],
      [
        ['WebGPU', result.webgpu],
        ['Adapter', adapterText(result)],
        ['Vendor', adapter?.vendor ?? ''],
        ['Architecture', adapter?.architecture ?? ''],
        ['Description', adapter?.description ?? ''],
        [
          'Fallback adapter',
          adapter?.fallback === null || adapter === null ? 'not reported' : String(adapter.fallback),
        ],
        ['User agent', result.userAgent],
        ['Clock', result.clock],
        ['Date', result.date],
      ],
    ),
    ...result.models.map((model) => renderModel(model)),
  )
}

async function report(result: DemoResult): Promise<void> {
  if (!new URLSearchParams(location.search).has('report')) return
  const response = await fetch('/result', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(result),
  })
  document.body.dataset.reported = String(response.ok)
}

async function start(): Promise<void> {
  const status = document.querySelector('#status')
  document.body.dataset.state = 'running'
  if (status !== null) status.textContent = 'Running both models on both backends...'
  const gpu = 'gpu' in navigator ? navigator.gpu : undefined
  const result = await runDemo({
    entries: { tag: tagPackage, retrieve: retrievePackage },
    gpu,
    userAgent: navigator.userAgent,
    now: () => performance.now(),
    clock: `performance.now, cross-origin isolated: ${String(crossOriginIsolated)}`,
    rounds: ROUNDS,
  })
  window.result = result
  render(result)
  if (status !== null) status.textContent = `Done. ${ROUNDS} timed passes over every input per backend.`
  document.body.dataset.state = 'done'
  await report(result)
}

document.querySelector('#copy')?.addEventListener('click', () => {
  if (window.result !== undefined) void navigator.clipboard.writeText(JSON.stringify(window.result, null, 2))
})
document.querySelector('#again')?.addEventListener('click', () => {
  void start()
})

start().catch((error: unknown) => {
  document.body.dataset.state = 'error'
  const status = document.querySelector('#status')
  if (status !== null) status.textContent = `The demo failed: ${error instanceof Error ? error.message : String(error)}`
})
