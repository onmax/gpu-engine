// Turns the ranking into the result an app uses: the id of the best row. The eval scores this result, and the shipped
// entry returns it.
import type { RetrieveMatch } from 'gpu-engine'

export type Result = string

export function decode(ranking: readonly RetrieveMatch[]): Result {
  return ranking[0]?.id ?? ''
}
