// The output mute `promote` puts around the package's code. SPEC.md section 6 (Promote, Output mute) and section 8.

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

export interface OutputMute {
  /** Attempts to print since `start`. */
  readonly attempts: () => number
  /** From now on the replacements write nothing and count each attempt. */
  readonly start: () => void
  /** Runs `print` past the replacements: `promote`'s own output. */
  readonly own: (print: () => void) => void
  /** Lets pending microtasks, `process.nextTick` callbacks and zero-delay timers run, so their attempts are counted. */
  readonly settle: () => Promise<void>
  /** Keeps the replacements in place for good; each later attempt calls `late`. */
  readonly hold: (late: () => void) => void
  /** Puts the original functions back. */
  readonly restore: () => void
}

/**
 * Replaces every printing `console` method and `process.stdout.write` and `process.stderr.write`. Until `start` the
 * replacements call the functions they replaced, so a reference saved now behaves as before and is muted later.
 */
export function muteOutput(): OutputMute {
  let muted = false
  let owned = 0
  let attempts = 0
  let late: (() => void) | undefined
  const restores: (() => void)[] = []
  const replace = (target: Console | NodeJS.WriteStream, key: string) => {
    const own = Object.getOwnPropertyDescriptor(target, key)
    const original: unknown = Reflect.get(target, key)
    if (typeof original !== 'function') return
    const replacement = function (this: unknown, ...args: unknown[]): unknown {
      if (!muted || owned > 0) return Reflect.apply(original, this ?? target, args)
      attempts++
      late?.()
      const callback = args.at(-1)
      if (typeof callback === 'function') queueMicrotask(() => Reflect.apply(callback, undefined, []))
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
  replace(process.stdout, 'write')
  replace(process.stderr, 'write')
  return {
    attempts: () => attempts,
    start: () => {
      muted = true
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
      for (const undo of restores.splice(0).toReversed()) undo()
    },
  }
}
