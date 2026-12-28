// SPEC.md section 9, Loading and running: `loadModel` encodes a retrieve table in slices and yields between them.

import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { loadModel } from '../../src/index.ts'
import { plan } from '../../src/kit/plan.ts'
import { encodeRows, encodeTable } from '../../src/runtime/encode-table.ts'
import { driveJob } from '../../src/runtime/table.ts'
import type { TableRow } from '../../src/types.ts'
import { retrieveModel } from '../helpers/retrieve-task.ts'
import { seededWeights } from './model.ts'

const modelPlan = plan(retrieveModel)
const { weights, bytes } = seededWeights(retrieveModel, 4)
const words = ['open', 'save', 'file', 'dark', 'mode', 'zoom', 'print', 'é', '東京', '']

/** `name` is in every text: a load takes the rows of a live table with the same texts and would not encode them. */
function tableOf(name: string, rows: number, shift = 0): TableRow[] {
  return Array.from({ length: rows }, (_, index) => {
    const at = index + shift
    const text = [words[at % 10], words[(at * 7 + 3) % 10], `n${at % 97}`].join(' ')
    return { id: `row-${index}`, text: at % 13 === 0 ? name : `${text} ${name}` }
  })
}

const encodeInSlices = (table: readonly TableRow[]) =>
  driveJob({ steps: encodeRows(modelPlan, weights, table), slices: 0 })

/** A step that ends a slice at every reading of the clock. */
const SLICE = 5

/** A clock that moves `step` ms on each reading, so slices end after a known number of rows on any machine. */
function steppedClock(step: number): void {
  let now = 0
  vi.spyOn(performance, 'now').mockImplementation(() => (now += step))
}

/** A load that shares no rows: the modules it runs in are its own. */
async function loadAlone(file: Uint8Array, table: readonly TableRow[]) {
  vi.resetModules()
  const own = await import('../../src/index.ts')
  return own.loadModel(file, { backend: 'cpu', table })
}

async function ranking(load: ReturnType<typeof loadModel>) {
  return (await load).run('open the file')
}

/** Counts the channels opened and the ports closed. */
function countChannels(): { opened: number; closed: number } {
  const count = { opened: 0, closed: 0 }
  const Native = MessageChannel
  vi.stubGlobal(
    'MessageChannel',
    class extends Native {
      constructor() {
        super()
        count.opened++
        const close = this.port1.close.bind(this.port1)
        this.port1.close = () => {
          count.closed++
          close()
        }
      }
    },
  )
  return count
}

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('the sliced table encode', () => {
  it('lets timers and other tasks run during a large load', async () => {
    steppedClock(SLICE)
    const events: string[] = []
    let turns = 0
    let loading = true
    const turn = () => {
      turns++
      if (loading) setImmediate(turn)
    }
    setImmediate(turn)
    setTimeout(() => events.push('timer'), 1)
    // Real time passes for the timer in the turns above, whatever the stepped clock says.
    const model = await loadModel(bytes, { backend: 'cpu', table: tableOf('timers', 5000) })
    loading = false
    events.push('loaded')
    expect(events).toEqual(['timer', 'loaded'])
    expect(turns).toBeGreaterThan(200)
    expect((await model.run('open file'))[1]).toHaveLength(5000)
  })

  it('lets another task run during a large load on the real clock', async () => {
    let ran = false
    setImmediate(() => {
      ran = true
    })
    await loadModel(bytes, { backend: 'cpu', table: tableOf('clock', 50_000) })
    expect(ran).toBe(true)
  })

  it('gives the bits of the synchronous encode, and closes each channel it opens', async () => {
    const table = tableOf('bits', 300)
    const whole = encodeTable(modelPlan, weights, table)
    const channels = countChannels()
    steppedClock(SLICE)
    expect(await encodeInSlices(table)).toEqual(whole)
    expect(channels.opened).toBeGreaterThan(5)
    expect(channels.closed).toBe(channels.opened)
  })

  it.each([
    ['50% duplicates', 50],
    ['90% duplicates', 10],
    ['adjacent duplicates', 1],
  ])('matches synchronous encode bit-for-bit across yields on %s', async (_name, uniqueCount) => {
    const table: TableRow[] = Array.from({ length: 300 }, (_, i) => ({
      id: `dup-${i}`,
      text: uniqueCount === 1 ? `adj group ${Math.floor(i / 10)}` : `dup row text ${i % uniqueCount}`,
    }))
    const whole = encodeTable(modelPlan, weights, table)
    const channels = countChannels()
    steppedClock(SLICE)
    const sliced = await encodeInSlices(table)
    expect(sliced.ids).toEqual(whole.ids)
    expect(sliced.rows).toBe(whole.rows)
    expect(sliced.size).toBe(whole.size)
    for (let i = 0; i < whole.vectors.length; i++) {
      expect(Object.is(sliced.vectors[i], whole.vectors[i])).toBe(true)
    }
    expect(channels.opened).toBeGreaterThan(5)
    expect(channels.closed).toBe(channels.opened)
  })

  it('never yields when the encode fits one slice or the clock stands still', async () => {
    const channels = countChannels()
    const table = tableOf('one slice', 300)
    const whole = encodeTable(modelPlan, weights, table)
    for (const step of [0, 4.9 / 300]) {
      steppedClock(step)
      expect(await encodeInSlices(table)).toEqual(whole)
      vi.restoreAllMocks()
    }
    expect(channels.opened).toBe(0)
  })

  it('can end a slice after every long row, and does not yield after the last one', async () => {
    const channels = countChannels()
    steppedClock(SLICE)
    const table = Array.from({ length: 20 }, (_, index) => ({ id: `row-${index}`, text: 'word '.repeat(100) }))
    await encodeInSlices(table)
    expect(channels.opened).toBe(19)
  })

  it.each(['MessageChannel', 'performance'])('encodes in one stretch in a runtime without %s', async (name) => {
    const table = tableOf('without', 300)
    const whole = encodeTable(modelPlan, weights, table)
    steppedClock(SLICE)
    vi.stubGlobal(name, undefined)
    expect(await encodeInSlices(table)).toEqual(whole)
  })

  it('encodes the rest in one stretch when a channel throws, also for loads that share the encode', async () => {
    const table = tableOf('throws', 300)
    const expected = await ranking(loadAlone(bytes, table))
    let opened = 0
    const Native = MessageChannel
    vi.stubGlobal(
      'MessageChannel',
      class extends Native {
        constructor() {
          super()
          // Not for ever, so a load that keeps trying fails the test instead of hanging it.
          if (opened++ < 1000) throw new Error('no channel')
        }
      },
    )
    steppedClock(SLICE)
    const loads = [1, 2, 3].map(() => ranking(loadModel(bytes, { backend: 'cpu', table })))
    expect(await Promise.all(loads)).toEqual([expected, expected, expected])
    expect(opened).toBeLessThanOrEqual(3)
  })

  it('gives overlapping loads with other tables and weights the results they get alone', async () => {
    const other = seededWeights(retrieveModel, 9).bytes
    const cases = [
      { file: bytes, table: tableOf('one', 200) },
      { file: other, table: tableOf('two', 150, 5) },
      { file: bytes, table: tableOf('three', 90, 31) },
    ]
    const alone = []
    for (const { file, table } of cases) alone.push(await ranking(loadAlone(file, table)))
    steppedClock(SLICE)
    const together = cases.map(({ file, table }) => ranking(loadModel(file, { backend: 'cpu', table })))
    expect(await Promise.all(together)).toEqual(alone)
  })

  it('reads the weights, the options and every row before the first yield', async () => {
    const expected = await ranking(loadAlone(bytes, tableOf('changed', 200)))
    const channels = countChannels()
    steppedClock(SLICE)
    const file = bytes.slice()
    const table = tableOf('changed', 200).map((row) => ({ ...row }))
    const requestAdapter = vi.fn(() => Promise.resolve(null))
    const options = { backend: 'webgpu' as const, table, gpu: { requestAdapter } }
    const cpu = loadModel(file, { backend: 'cpu', table })
    const webgpu = loadModel(file, options)
    file.fill(0)
    for (const row of table) Object.assign(row, { id: 'changed', text: 'changed' })
    table.length = 1
    Object.assign(options, { gpu: undefined, backend: 'cpu', table: [] })
    expect(await (await cpu).run('open the file')).toEqual(expected)
    expect((await webgpu).inspect().reason).toContain('found no adapter')
    expect(requestAdapter).toHaveBeenCalledTimes(1)
    expect(channels.opened).toBeGreaterThan(5)
  })

  it('names a bad late row before it encodes or yields', async () => {
    const channels = countChannels()
    steppedClock(SLICE)
    const table = tableOf('late', 500)
    table[498] = { id: 'row-3', text: 'x' }
    table[499] = { id: '', text: 'x' }
    const model = await loadModel(bytes, { backend: 'cpu', table })
    const [error] = await model.run('open')
    expect(error).toMatchObject({
      code: 'RUN_TABLE_MISSING',
      message: 'table[498] repeats the id of an earlier row',
    })
    expect(channels.opened).toBe(0)
  })

  it('requests the adapter after the encode', async () => {
    const channels = countChannels()
    steppedClock(SLICE)
    let openedBefore = 0
    const requestAdapter = () => {
      openedBefore = channels.opened
      return Promise.resolve(null)
    }
    const model = await loadModel(bytes, { backend: 'webgpu', table: tableOf('adapter', 200), gpu: { requestAdapter } })
    expect(model.inspect().reason).toContain('RUN_BACKEND_UNAVAILABLE')
    expect(openedBefore).toBeGreaterThan(5)
    expect(openedBefore).toBe(channels.opened)
  })

  it.each([
    ['', ''],
    [' when a message cannot be sent', "MessagePort.prototype.postMessage = () => { throw new Error('refused') }"],
  ])('keeps a Node process alive until the load ends, and no longer%s', (_, setup) => {
    const tableSrc = fileURLToPath(new URL('../../src/runtime/table.ts', import.meta.url))
    const encodeSrc = fileURLToPath(new URL('../../src/runtime/encode-table.ts', import.meta.url))
    const script = `
      import { driveJob } from ${JSON.stringify(tableSrc)}
      import { encodeRows } from ${JSON.stringify(encodeSrc)}
      ${setup}
      let now = 0
      performance.now = () => (now += 5)
      const definition = { input: { kind: 'tokens', max: 8, rows: [{ kind: 'shape' }] } }
      const table = Array.from({ length: 100 }, (_, index) => ({ id: 'r' + index, text: 'a b '.repeat(80) }))
      const plan = { definition, outWidth: 0, maxTokens: 8, slots: 2, size: 0, ops: [] }
      const { rows } = await driveJob({ steps: encodeRows(plan, new Float32Array(0), table), slices: 0 })
      console.log(rows)
    `
    // Exit code 13 would mean the process ended before the load; a port left open would run into the timeout.
    const child = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
      encoding: 'utf8',
      timeout: 30_000,
    })
    expect({ status: child.status, out: child.stdout.trim() }, child.stderr).toEqual({ status: 0, out: '100' })
  })
})
