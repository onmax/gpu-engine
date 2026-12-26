// How a WGSL pass spreads its invocations over a dispatch (SPEC.md section 9, Dispatch size). Browser-safe.

/** Invocations in one workgroup of every pass. */
export const WORKGROUP = 64

/** Workgroups WebGPU's default `maxComputeWorkgroupsPerDimension` allows in one dimension of a dispatch. */
const MAX_WORKGROUPS = 65535

/**
 * WGSL for the number of an invocation in its run, from `id`, the global invocation id. Rows of workgroups past the
 * first exist only when one row cannot hold them all, so every row before the last is full.
 */
export const INVOCATION = `id.y * ${MAX_WORKGROUPS * WORKGROUP}u + id.x`

/** WGSL for the number of a workgroup in its run, from `id`, the workgroup id, for a pass that gives a workgroup one channel. */
export const GROUP = `id.y * ${MAX_WORKGROUPS}u + id.x`

/** Workgroups for at least `invocations` invocations in x and y, once for each run in z. The rest return early. */
export function workgroups(invocations: number, runs = 1): readonly [x: number, y: number, z: number] {
  const count = Math.ceil(invocations / WORKGROUP)
  return [Math.min(count, MAX_WORKGROUPS), Math.ceil(count / MAX_WORKGROUPS), runs]
}
