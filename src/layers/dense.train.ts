import type { TrainOp } from '../kit/ops.ts'
import { projectionTrain } from '../kit/projection.train.ts'
import type { DenseLayer } from '../types.ts'

export const denseTrain: TrainOp<DenseLayer> = projectionTrain
