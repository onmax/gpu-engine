// Training registry: initialisation and backward passes. Imported by the trainer only.

import type { TrainRegistry } from '../kit/ops.ts'
import { biScanTrain } from './biscan.train.ts'
import { convTrain } from './conv.train.ts'
import { denseTrain } from './dense.train.ts'
import { embedTrain } from './embed.train.ts'

export const trainOps: TrainRegistry = { embed: embedTrain, conv: convTrain, biScan: biScanTrain, dense: denseTrain }
