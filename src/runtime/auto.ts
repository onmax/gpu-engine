// The `auto` threshold rule (SPEC.md section 9, Backend rules). Owner: W1; P0 measured the threshold.

import type { Availability } from '../types.ts'

/**
 * Multiply-adds per run including retrieve scoring from which `auto` runs on WebGPU instead of the CPU, on a software
 * adapter and on one without a name. Measured by scripts/bench-threshold.ts (each cell the median of five sweeps) and
 * recorded in docs/measurements/auto-threshold.json, which a test keeps equal to this. Measured on a software adapter
 * (llvmpipe) on a shared VM.
 */
export const AUTO_WEBGPU_MIN_MACS = 51_314_688

/**
 * The same threshold on a hardware adapter: 15 times the crossover the same script measured on one GPU
 * (apple metal-3, Apple M4), recorded in docs/measurements/auto-threshold-hardware.json. A test keeps the two equal,
 * and at least 4 times the crossover. The margin covers GPUs that are slower next to their CPU than that one. Real
 * browser: not run.
 */
export const AUTO_WEBGPU_HARDWARE_MIN_MACS = 12_828_672

/** A threshold and the constant it comes from, which the reasons name. */
export interface Threshold {
  readonly name: string
  readonly macs: number
}

export function workText(macsPerToken: number, tokens: string, scoreMacs = 0): string {
  return `${macsPerToken} multiply-adds per token * ${tokens}${scoreMacs ? ` + ${scoreMacs} for scoring` : ''}`
}

/**
 * The threshold rule for a run of `tokens` tokens when a WebGPU device is ready: the CPU below `threshold.macs`
 * multiply-adds, WebGPU from there. The reason names the rule and the numbers. `thresholdFor` picks the threshold.
 */
export function chooseBackend(macsPerToken: number, tokens: number, threshold: Threshold, scoreMacs = 0): Availability {
  const work = macsPerToken * tokens + scoreMacs
  const numbers = `${workText(macsPerToken, `${tokens} tokens`, scoreMacs)} = ${work}`
  if (work < threshold.macs) {
    return {
      backend: 'cpu',
      reason: `auto chose cpu by the rule "below the WebGPU threshold": ${numbers} < ${threshold.name} = ${threshold.macs}`,
    }
  }
  return {
    backend: 'webgpu',
    reason: `auto chose webgpu by the rule "at or above the WebGPU threshold": ${numbers} >= ${threshold.name} = ${threshold.macs}`,
  }
}
