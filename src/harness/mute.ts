// The output mute `promote` puts around the package's code. SPEC.md section 6 (Promote, Output mute) and section 8.

import fs from 'node:fs'
import { syncBuiltinESMExports } from 'node:module'
import { setImmediate as nextTurn, setTimeout as delay } from 'node:timers/promises'

/** The `console` methods that print. */
const printingMethods = [
  'log',
  'info',
  'warn',
  'error',
  'debug',
  'trace',
  'dir',
  'dirxml',
  'table',
  'group',
  'groupCollapsed',
  'assert',
  'count',
  'timeLog',
  'timeEnd',
] as const

/** The `node:fs` functions that write to a file descriptor or a path given as their first argument. */
const fdWriters = [
  'write',
  'writeSync',
  'writev',
  'writevSync',
  'writeFile',
  'writeFileSync',
  'appendFile',
  'appendFileSync',
] as const

/** The process's own output descriptors: stdout and stderr. */
const outputDescriptors = new Set([1, 2])

/** The events an unhandled error raises. */
const errorEvents = ['unhandledRejection', 'uncaughtException'] as const

/** The objects whose printing functions the mute replaces. */
type Patched = Console | NodeJS.WriteStream | NodeJS.Process | typeof fs

/** What a late attempt was: a print, or an unhandled error. */
export type LateKind = 'print' | 'error'

export interface OutputMute {
  /** Attempts to print since `start`. */
  readonly attempts: () => number
  /** Unhandled promise rejections and uncaught exceptions since `start`. */
  readonly errors: () => number
  /** From now on the replacements write nothing and count each attempt, and unhandled errors are counted unprinted. */
  readonly start: () => void
  /** Runs `print` past the replacements: `promote`'s own output. */
  readonly own: (print: () => void) => void
  /** Lets pending microtasks, `process.nextTick` callbacks and zero-delay timers run, so their attempts are counted. */
  readonly settle: () => Promise<void>
  /** Keeps the replacements and the error listeners in place for good; each later attempt or error calls `late`. */
  readonly hold: (late: (kind: LateKind) => void) => void
  /** Puts the original functions and error listeners back. */
  readonly restore: () => void
}

/** A listener `process.rawListeners` returned: a function, typed so it can be added again. */
function isListener(value: unknown): value is (...args: unknown[]) => void {
  return typeof value === 'function'
}

/** Whether a `node:fs` call's first argument is stdout or stderr. */
function toOutput(args: readonly unknown[]): boolean {
  return typeof args[0] === 'number' && outputDescriptors.has(args[0])
}

/** Whether a stream's `end` call carries a chunk to write. */
function endsWithChunk(args: readonly unknown[]): boolean {
  const [chunk] = args
  return chunk !== undefined && chunk !== null && typeof chunk !== 'function'
}

/**
 * Replaces every printing `console` method, `write` and `end` on `process.stdout` and `process.stderr`,
 * `process._rawDebug`, and the `node:fs` writers for descriptors 1 and 2. Until `start` the replacements call the
 * functions they replaced, so a reference saved now behaves as before and is muted later.
 */
export function muteOutput(): OutputMute {
  let muted = false
  let owned = 0
  let attempts = 0
  let errors = 0
  let late: ((kind: LateKind) => void) | undefined
  const restores: (() => void)[] = []
  const replace = (target: Patched, key: string, mutes: (args: readonly unknown[]) => boolean = () => true) => {
    const own = Object.getOwnPropertyDescriptor(target, key)
    const original: unknown = Reflect.get(target, key)
    if (typeof original !== 'function') return
    const replacement = function (this: unknown, ...args: unknown[]): unknown {
      if (!muted || owned > 0 || !mutes(args)) return Reflect.apply(original, this ?? target, args)
      attempts++
      late?.('print')
      const callback = args.at(-1)
      if (typeof callback === 'function') queueMicrotask(() => Reflect.apply(callback, undefined, [null]))
      return true
    }
    Object.defineProperty(target, key, {
      value: replacement,
      writable: true,
      configurable: true,
      enumerable: own?.enumerable ?? false,
    })
    restores.push(() => {
      if (own === undefined) Reflect.deleteProperty(target, key)
      else Object.defineProperty(target, key, own)
    })
  }
  for (const method of printingMethods) replace(console, method)
  for (const stream of [process.stdout, process.stderr]) {
    replace(stream, 'write')
    replace(stream, 'end', endsWithChunk)
  }
  replace(process, '_rawDebug')
  for (const writer of fdWriters) replace(fs, writer, toOutput)
  // `import { writeSync } from 'node:fs'` binds the ES module export, which follows the object only once synced.
  syncBuiltinESMExports()

  const onError = () => {
    errors++
    late?.('error')
  }
  const detached = new Map<string, ReturnType<typeof process.rawListeners>>()
  const takeErrors = () => {
    for (const event of errorEvents) {
      detached.set(event, process.rawListeners(event))
      process.removeAllListeners(event)
      process.on(event, onError)
    }
  }
  const giveErrorsBack = () => {
    for (const event of errorEvents) {
      const listeners = detached.get(event)
      if (listeners === undefined) continue
      process.removeListener(event, onError)
      // The listeners come back as they were taken, wrappers of `once` listeners included.
      for (const listener of listeners) if (isListener(listener)) process.on(event, listener)
    }
    detached.clear()
  }

  return {
    attempts: () => attempts,
    errors: () => errors,
    start: () => {
      muted = true
      takeErrors()
    },
    own: (print) => {
      owned++
      try {
        print()
      } finally {
        owned--
      }
    },
    settle: async () => {
      await delay(0)
      await nextTurn()
    },
    hold: (callback) => {
      late = callback
    },
    restore: () => {
      giveErrorsBack()
      for (const undo of restores.splice(0).toReversed()) undo()
      // Synced after the properties are back, so the named exports point at the originals too.
      syncBuiltinESMExports()
    },
  }
}
