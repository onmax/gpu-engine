// The `auto` threshold rule (SPEC.md section 9, Backend rules). Owner: W1; P0 measured the threshold.

import type { Availability } from '../types.ts'

/**
 * Multiply-adds per run (`macsPerToken * tokens`) from which `auto` runs on WebGPU instead of the CPU. Measured by
 * scripts/bench-threshold.ts (each cell the median of five sweeps) and recorded in
 * docs/measurements/auto-threshold.json, which a test keeps equal to this. Measured on a software adapter (llvmpipe)
 * on a shared VM; real GPU: not run, real browser: not run. A placeholder for real devices.
 */
export const AUTO_WEBGPU_MIN_MACS = 51_314_688

/**
 * The threshold rule for a run of `tokens` tokens when a WebGPU device is ready: the CPU below `minMacs` multiply-adds,
 * WebGPU from there. The reason names the rule and the numbers. The runtime passes `AUTO_WEBGPU_MIN_MACS`.
 */
export function chooseBackend(macsPerToken: number, tokens: number, minMacs: number): Availability {
  const work = macsPerToken * tokens
  const numbers = `${macsPerToken} multiply-adds per token * ${tokens} tokens = ${work}`
  if (work < minMacs) {
    return {
      backend: 'cpu',
      reason: `auto chose cpu by the rule "below the WebGPU threshold": ${numbers} < AUTO_WEBGPU_MIN_MACS = ${minMacs}`,
    }
  }
  return {
    backend: 'webgpu',
    reason: `auto chose webgpu by the rule "at or above the WebGPU threshold": ${numbers} >= AUTO_WEBGPU_MIN_MACS = ${minMacs}`,
  }
}
