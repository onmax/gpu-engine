# NEW_MODEL_NAME spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a short opinion and return `positive` or `negative`.

| Input                         | Result     |
| ----------------------------- | ---------- |
| `the soup was great`          | `positive` |
| `my phone is not good`        | `negative` |
| `I think the bus is not slow` | `positive` |

The model is a `pooled` head: one label for the whole input. `src/decode.ts` returns it as the result.

## Data

`NEW_MODEL_NAME.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train, dev and the sealed test set. Each set uses its own sentence frames, recorded as the row's `group`, and its own subjects, recorded as the row's `vocab`, so the data checks prove that dev and test hold frames and subjects the model never trained on. The opinion words and `not` are shared by every set.

## Judged by

- Metric: 1 when the label is right, else 0. The set score is the mean.
- Rule baseline `rules`: more good words than bad ones is `positive`. It does not see `not`.
- The model must beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `NEW_MODEL_NAME.model.ts`.

## Ship

`gpu-engine promote` writes `weights/NEW_MODEL_NAME.bin` and `src/weights.ts`. `npm run build` writes `dist/index.mjs` and its types, `dist/index.d.mts`; the module exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.
