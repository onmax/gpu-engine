// The output mute promote puts around the package's code (SPEC.md section 6, Output mute).
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'
import { muteOutput } from '../../src/harness/mute.ts'

afterEach(() => {
  vi.restoreAllMocks()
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
      mute.hold(late)
      setTimeout(() => process.stdout.write('late\n'), 5)
      await new Promise((resolve) => setTimeout(resolve, 20))
    } finally {
      mute.restore()
    }
    expect(late).toHaveBeenCalledTimes(1)
    expect(seen).toEqual([])
    expect(Reflect.get(process.stdout, 'write')).toBe(before)
  })
})
