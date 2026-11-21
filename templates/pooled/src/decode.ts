// Turns the head's label into the result an app uses. The eval scores this result, and the shipped entry returns it.
import type model from '../NEW_MODEL_NAME.model.ts'

export type Label = (typeof model)['head']['labels'][number]

export type Result = Label

export function decode(label: Label): Result {
  return label
}
