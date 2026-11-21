// loadModel and availability. Never reject, never throw. Owner: R1 (backend switch: W1, table: RH1).

import type { Availability, AvailabilityOptions, LoadOptions, Model, ModelDefinition } from '../types.ts'

/** Loads a weights file. A model that failed to load returns its load error from every `run`. */
export function loadModel<D extends ModelDefinition = ModelDefinition>(
  _weights: Uint8Array | ArrayBuffer,
  _options: LoadOptions<D>,
): Promise<Model<D>> {
  throw new Error('not implemented: R1')
}

/** Which backend would run, before anything loads. */
export function availability(_options: AvailabilityOptions = {}): Promise<Availability> {
  throw new Error('not implemented: R1')
}
