import type { ModelOutput } from 'gpu-engine'
import type model from './intent.model.ts'

type Intent = ModelOutput<typeof model>

const routes: Record<Intent, string> = {
  greet: '/hello',
  book: '/bookings/new',
  cancel: '/bookings/cancel',
  help: '/help',
}

/** Turns the intent into the route the app opens. */
export function decode(intent: Intent): string {
  return routes[intent]
}
