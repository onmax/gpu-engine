// How parity compares the CPU and WGSL decoded results (SPEC.md section 10, step 2). Arrays, typed arrays and plain
// objects are walked so the numbers in them match within the tolerance; every other value is left to Node's deep
// strict equality, which already tells a Date, a Set or a class instance apart from another kind and compares content.

import { isTypedArray } from 'node:util/types'
import { isDeepStrictEqual } from 'node:util'

const objectConstructorSource = Function.prototype.toString.call(Object)
const typedArrayPrototype: object = Object.getPrototypeOf(Uint8Array.prototype)

function isOrdinaryArray(value: unknown): value is readonly unknown[] {
  return Array.isArray(value) && Array.isArray(Object.getPrototypeOf(value))
}

function typedArrayKind(value: ArrayLike<unknown>): unknown {
  const prototype: object | null = Object.getPrototypeOf(value)
  if (prototype === null || !Object.hasOwn(prototype, 'BYTES_PER_ELEMENT')) return undefined
  return Reflect.get(typedArrayPrototype, Symbol.toStringTag, value)
}

function isPlainObject(value: unknown): value is Record<PropertyKey, unknown> {
  if (typeof value !== 'object' || value === null) return false
  const prototype: unknown = Object.getPrototypeOf(value)
  if (prototype === null) return true
  if (Object.getPrototypeOf(prototype) !== null) return false
  const constructor: unknown = Object.getOwnPropertyDescriptor(prototype, 'constructor')?.value
  return typeof constructor === 'function' && Function.prototype.toString.call(constructor) === objectConstructorSource
}

function enumerableKeys(value: Record<PropertyKey, unknown>): (string | symbol)[] {
  return Reflect.ownKeys(value).filter((key) => Object.prototype.propertyIsEnumerable.call(value, key))
}

function sameItems(
  a: ArrayLike<unknown>,
  b: ArrayLike<unknown>,
  compare: (left: unknown, right: unknown) => boolean,
): boolean {
  if (a.length !== b.length) return false
  // Indexing reads a hole as undefined; `every` would skip it.
  for (let index = 0; index < a.length; index++) {
    if (!compare(a[index], b[index])) return false
  }
  return true
}

/** Whether two decoded results match, numbers within `tolerance`. Symmetric in `a` and `b`. */
export function sameResult(a: unknown, b: unknown, tolerance: number): boolean {
  const leftAncestors = new Map<object, object>()
  const rightAncestors = new Set<object>()

  function compareChildren(
    left: readonly unknown[] | Record<PropertyKey, unknown>,
    right: readonly unknown[] | Record<PropertyKey, unknown>,
    walk: () => boolean,
  ): boolean {
    if (leftAncestors.has(left) || rightAncestors.has(right)) return leftAncestors.get(left) === right
    leftAncestors.set(left, right)
    rightAncestors.add(right)
    try {
      return walk()
    } finally {
      leftAncestors.delete(left)
      rightAncestors.delete(right)
    }
  }

  function compare(left: unknown, right: unknown): boolean {
    if (typeof left === 'number' && typeof right === 'number') {
      return Number.isFinite(left) && Number.isFinite(right) && Math.abs(left - right) <= tolerance
    }
    if (isOrdinaryArray(left) && isOrdinaryArray(right)) {
      return compareChildren(left, right, () => sameItems(left, right, compare))
    }
    if (isTypedArray(left) && isTypedArray(right)) {
      const leftKind = typedArrayKind(left)
      const rightKind = typedArrayKind(right)
      if (leftKind !== undefined && rightKind !== undefined) {
        return leftKind === rightKind && sameItems(left, right, compare)
      }
    }
    if (isPlainObject(left) && isPlainObject(right)) {
      return compareChildren(left, right, () => {
        const keys = enumerableKeys(left)
        return (
          keys.length === enumerableKeys(right).length &&
          keys.every((key) => Object.prototype.propertyIsEnumerable.call(right, key) && compare(left[key], right[key]))
        )
      })
    }
    return isDeepStrictEqual(left, right)
  }

  return compare(a, b)
}
