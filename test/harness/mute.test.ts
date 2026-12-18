// The output mute promote puts around the package's code (SPEC.md section 6, Output mute).
import fs, { writeSync } from 'node:fs'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { syncBuiltinESMExports } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { muteOutput } from '../../src/harness/mute.ts'

afterEach(() => {
  vi.restoreAllMocks()
  // A restored spy on `fs` leaves the `node:fs` named exports on the spy until they are synced.
  syncBuiltinESMExports()
})

function recordStdout(): string[] {
  const seen: string[] = []
  vi.spyOn(process.stdout, 'write').mockImplementation((chunk: unknown) => {
    seen.push(String(chunk))
    return true
  })
  vi.spyOn(console, 'log').mockImplementation((...args: unknown[]) => {
    seen.push(args.map(String).join(' '))
  })
  return seen
}

describe('muteOutput', () => {
  it('passes output through until start, then mutes references saved before start and counts each attempt', () => {
    const seen = recordStdout()
    const mute = muteOutput()
    const saved = process.stdout.write.bind(process.stdout)
    const log = console.log
    try {
      saved('before\n')
      mute.start()
      saved('after\n')
      log('after')
      process.stdout.write('after\n')
      mute.own(() => process.stdout.write('own\n'))
    } finally {
      mute.restore()
    }
    expect(seen).toEqual(['before\n', 'own\n'])
    expect(mute.attempts()).toBe(3)
  })

  it('settle lets microtasks, nextTick callbacks and zero-delay timers run, so their attempts are counted', async () => {
    const seen = recordStdout()
    const mute = muteOutput()
    try {
      mute.start()
      queueMicrotask(() => console.log('microtask'))
      process.nextTick(() => process.stdout.write('tick\n'))
      setTimeout(() => console.log('timer'), 0)
      expect(mute.attempts()).toBe(0)
      await mute.settle()
    } finally {
      mute.restore()
    }
    expect(mute.attempts()).toBe(3)
    expect(seen).toEqual([])
  })

  it('hold keeps the mute and reports each later attempt; restore puts the originals back', async () => {
    const seen = recordStdout()
    const before: unknown = Reflect.get(process.stdout, 'write')
    const mute = muteOutput()
    const late = vi.fn()
    try {
      mute.start()
      // Resolves on the report itself, so no timer has to outlast the late write.
      const reported = new Promise((resolve) => {
        mute.hold((kind) => {
          late(kind)
          resolve(kind)
        })
      })
      setTimeout(() => process.stdout.write('late\n'), 0)
      expect(await reported).toBe('print')
    } finally {
      mute.restore()
    }
    expect(late).toHaveBeenCalledTimes(1)
    expect(seen).toEqual([])
    expect(Reflect.get(process.stdout, 'write')).toBe(before)
  })

  it('mutes and counts fs writes to descriptors 1 and 2, process._rawDebug and stream end, and passes other descriptors through', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'gpu-engine-mute-'))
    const path = join(dir, 'kept.txt')
    // Spies first, so the mute wraps them and nothing reaches the real descriptors even when it fails.
    const descriptor = vi.spyOn(fs, 'writeSync').mockImplementation(() => 0)
    const rawDebug = vi.fn()
    const originalRawDebug: unknown = Reflect.get(process, '_rawDebug')
    Reflect.set(process, '_rawDebug', rawDebug)
    const end = vi.spyOn(process.stderr, 'end').mockImplementation(() => process.stderr)
    const before: unknown = Reflect.get(fs, 'writeSync')
    const mute = muteOutput()
    const fd = fs.openSync(path, 'w')
    try {
      mute.start()
      fs.writeSync(1, 'leak\n')
      fs.writeSync(2, 'leak\n')
      writeSync(2, 'named import\n')
      fs.writeFileSync(2, 'leak\n')
      fs.appendFileSync(1, 'leak\n')
      await new Promise((resolve) => {
        fs.write(2, 'leak\n', resolve)
      })
      Reflect.apply(Reflect.get(process, '_rawDebug'), process, ['leak'])
      process.stderr.end('leak\n')
      fs.writeFileSync(fd, 'kept')
    } finally {
      mute.restore()
      fs.closeSync(fd)
      Reflect.set(process, '_rawDebug', originalRawDebug)
    }
    expect(mute.attempts()).toBe(8)
    expect(rawDebug).not.toHaveBeenCalled()
    expect(end).not.toHaveBeenCalled()
    expect(await readFile(path, 'utf8')).toBe('kept')
    expect(descriptor).not.toHaveBeenCalled()
    expect(Reflect.get(fs, 'writeSync')).toBe(before)
    await rm(dir, { recursive: true, force: true })
  })

  it('restore puts back the node:fs named exports as well as the object properties', () => {
    const original = writeSync
    expect(Reflect.get(fs, 'writeSync')).toBe(original)
    const mute = muteOutput()
    expect(writeSync).not.toBe(original)
    mute.start()
    mute.restore()
    expect(Reflect.get(fs, 'writeSync')).toBe(original)
    expect(writeSync).toBe(original)
  })

  it('takes unhandled rejections and uncaught exceptions from start until restore, counting them unprinted', async () => {
    const before = process.rawListeners('unhandledRejection')
    const mute = muteOutput()
    try {
      mute.start()
      void Promise.reject(new Error('leak'))
      setTimeout(() => {
        throw new Error('leak')
      }, 0)
      await mute.settle()
    } finally {
      mute.restore()
    }
    expect(mute.errors()).toBe(2)
    expect(process.rawListeners('unhandledRejection')).toEqual(before)
  })
})
