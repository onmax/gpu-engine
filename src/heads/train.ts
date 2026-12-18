// Head training registry: backward passes, gold encoding and losses. Imported by the trainer only.

import type { HeadTrainRegistry } from '../kit/ops.ts'
import { pooledTrain } from './pooled.train.ts'
import { retrieveTrain } from './retrieve.train.ts'
import { tagTrain } from './tag.train.ts'

export const headTrainOps: HeadTrainRegistry = { tag: tagTrain, pooled: pooledTrain, retrieve: retrieveTrain }
