// What an adapter's info says about it: its name, whether it is a software rasterizer, and which measured `auto`
// threshold it takes (SPEC.md section 9, Backend rules). The harness and the runtime share this one classification.
// Browser-safe, and small: it loads with the CPU runtime, before any WebGPU code.

import { AUTO_WEBGPU_HARDWARE_MIN_MACS, AUTO_WEBGPU_MIN_MACS, type Threshold } from './auto.ts'

type AdapterInfo = Partial<GPUAdapterInfo> | undefined | null

const softwareAdapters = /llvmpipe|lavapipe|swiftshader|softpipe|\bwarp\b|software/iu

/** Whether an adapter's name says it is a software rasterizer; parity counts any other adapter as a real GPU. */
export function isSoftware(adapter: string): boolean {
  return softwareAdapters.test(adapter)
}

const UNNAMED = 'unnamed adapter'

/** Vendor, architecture and description from adapter info, or `unnamed adapter` without it, as in some browsers. */
export function infoName(info: AdapterInfo): string {
  if (info === undefined || info === null) return UNNAMED
  return [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || UNNAMED
}

/** The name of an adapter, from `adapter.info`. */
export function adapterName(adapter: { readonly info?: AdapterInfo }): string {
  return infoName(adapter.info)
}

/**
 * The threshold `auto` uses on an adapter. The hardware threshold needs a name that is not a software rasterizer's
 * and no `isFallbackAdapter`; an adapter without a name may be anything, so it keeps the higher threshold.
 */
export function thresholdFor(info: AdapterInfo): Threshold {
  const name = infoName(info)
  const hardware = name !== UNNAMED && !isSoftware(name) && info?.isFallbackAdapter !== true
  return hardware
    ? { name: 'AUTO_WEBGPU_HARDWARE_MIN_MACS', macs: AUTO_WEBGPU_HARDWARE_MIN_MACS }
    : { name: 'AUTO_WEBGPU_MIN_MACS', macs: AUTO_WEBGPU_MIN_MACS }
}
