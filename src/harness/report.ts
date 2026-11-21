// report.json, MODEL_CARD.md and RESULTS.md. Pure renderers, so verify can regenerate and diff. Owner: H4.

import type { ParityFile, Report } from '../types.ts'

/** The generated model card. */
export function renderModelCard(_report: Report, _parity: ParityFile | null): string {
  throw new Error('not implemented: H4')
}

/** The generated results page. */
export function renderResults(_report: Report): string {
  throw new Error('not implemented: H4')
}
