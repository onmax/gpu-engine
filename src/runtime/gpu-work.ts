// GPU work inside error scopes, for the program and its batches. Browser-safe: no `node:` imports.

/** Starts work and pops every scope synchronously. Work always settles to a result, even if the caller stops waiting. */
export function scopedGpuWork<T>(device: GPUDevice, start: () => T | Promise<T>) {
  const filters = ['out-of-memory', 'validation', 'internal'] as const
  for (const filter of filters.toReversed()) device.pushErrorScope(filter)
  const pending = new Promise<T>((resolve) => resolve(start()))
  const work = pending.then<PromiseFulfilledResult<T>, PromiseRejectedResult>(
    (value) => ({ status: 'fulfilled', value }),
    (reason: unknown) => ({ status: 'rejected', reason }),
  )
  const error = Promise.allSettled(filters.map(() => device.popErrorScope())).then((scopes) => {
    for (const [index, scope] of scopes.entries()) {
      if (scope.status === 'rejected') {
        const reason: unknown = scope.reason
        return `while popping the ${filters[index]} scope: ${reason instanceof Error ? reason.message : String(reason)}`
      }
      if (scope.value) return `${filters[index]}: ${scope.value.message}`
    }
    return undefined
  })
  return { work, error }
}
