# NEW_MODEL_NAME spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a short sentence about a number of things and return `{ count, item }`: the number and the thing counted.

| Input                                   | Result                          |
| --------------------------------------- | ------------------------------- |
| `Ana bought 12 apples`                  | `{ count: 12, item: 'apples' }` |
| `Ben has 40 spare chairs left`          | `{ count: 40, item: 'chairs' }` |
| `Chloe needs 3 more cups for the party` | `{ count: 3, item: 'cups' }`    |

The model is a `tag` head: one label per token, `count`, `item` or `other`. `src/decode.ts` turns the tags into the result.

## Data

`NEW_MODEL_NAME.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train, dev and the sealed test set. Each set uses its own sentence frames, recorded as the row's `group`, and its own people's names, recorded as the row's `vocab`, so the data checks prove that dev and test hold frames and names the model never trained on. The items, the numbers and a word such as `spare` before the item are shared by every set.

## Judged by

- Metric: 1 when both `count` and `item` are right, else 0. The set score is the mean.
- Rule baseline `rules`: the first number is the count and the word after it is the item. It fails when a word such as `spare` comes between them.
- The model must beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `NEW_MODEL_NAME.model.ts`.

## Ship

`gpu-engine promote` writes `weights/NEW_MODEL_NAME.bin` and `src/weights.ts`. `npm run build` writes `dist/index.mjs` and its types, `dist/index.d.mts`; the module exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.
