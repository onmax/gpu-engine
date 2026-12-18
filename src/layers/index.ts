// Forward registry for the runtime and the trainer. Browser-safe: no training code.

import type { ForwardRegistry } from '../kit/ops.ts'
import { biScan } from './biscan.ts'
import { conv } from './conv.ts'
import { dense } from './dense.ts'
import { embed } from './embed.ts'

export const forwardOps: ForwardRegistry = { embed, conv, biScan, dense }
