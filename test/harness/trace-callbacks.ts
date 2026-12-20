/**
 * Every call of a function the user's eval file supplies (metric, decode, baselines, generators, any hook), with its
 * path in the definition and its arguments as JSON. The loaded project is rebuilt with each function wrapped.
 */
export function traceCallbacks() {
  const recorded: { path: string; args: string }[] = []
  const wrap = (value: unknown, path: string): unknown => {
    if (typeof value === 'function') {
      return (...args: unknown[]) => {
        recorded.push({ path, args: JSON.stringify(args) })
        return Reflect.apply(value, undefined, args)
      }
    }
    if (Array.isArray(value)) return value.map((item, index) => wrap(item, `${path}.${index}`))
    if (typeof value !== 'object' || value === null) return value
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, wrap(item, `${path}.${key}`)]))
  }
  return {
    calls: recorded,
    instrument: <P extends { evaluation: unknown }>(project: P): P => ({
      ...project,
      evaluation: wrap(project.evaluation, 'eval'),
    }),
  }
}
