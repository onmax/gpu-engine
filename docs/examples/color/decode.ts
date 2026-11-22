import type { ModelOutput } from 'gpu-engine'
import type model from './color.model.ts'

/** Turns the three channel values into a hex color such as `#2e8b57`. */
export function decode(rgb: ModelOutput<typeof model>): string {
  const hex = rgb.map((value) =>
    Math.round(Math.min(1, Math.max(0, value)) * 255)
      .toString(16)
      .padStart(2, '0'),
  )
  return `#${hex.join('')}`
}
