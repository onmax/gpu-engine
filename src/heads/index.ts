// Head forward registry for the runtime and the trainer. Browser-safe: no training code.

import type { HeadForwardRegistry } from '../kit/ops.ts'
import { pooled } from './pooled.ts'
import { retrieve } from './retrieve.ts'
import { tag } from './tag.ts'

export const headForwardOps: HeadForwardRegistry = { tag, pooled, retrieve }
