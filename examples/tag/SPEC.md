# unit-phrases spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a short unit conversion phrase and return `{ amount, from, to }`: the number, the unit converted from and the unit converted to.

| Input                                | Result                                                |
| ------------------------------------ | ----------------------------------------------------- |
| `12 kg to pounds`                    | `{ amount: 12, from: 'kg', to: 'pounds' }`            |
| `how many feet in 3 miles`           | `{ amount: 3, from: 'miles', to: 'feet' }`            |
| `convert 2.5 square meters to acres` | `{ amount: 2.5, from: 'square meters', to: 'acres' }` |

The model is a `tag` head: one label per token, `amount`, `from`, `to` or `none`. A unit can be several words, and an amount several tokens (`2.5` is `2`, `.`, `5`). `src/decode.ts` takes the first run of tokens with each label, as it stands in the input; the amount drops its commas and becomes a number.

## Data

`unit-phrases.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train (1,200 rows), dev (300) and the sealed test set (300). Every row carries `expect`, the result it should decode to.

- Groups are sentence frames, such as `how many {to} in {amount} {from}`. No frame is shared between sets: dev and test are written in frames the model never trained on.
- Each set has its own unit words, recorded in the row's `vocab`. Train converts metres, kilograms, litres and the like; dev and test use units the model never saw, so it has to find the units from the words around them: after a number, after `to`, `in` or `into`, after `how many`.
- Amounts are whole numbers, decimals such as `2.5` and thousands such as `1,500`. A fifth of the phrases start with a capital letter and a quarter end with `?`.

## Judged by

- Metric: 1 when `amount`, `from` and `to` all match `expect`, else 0. The set score is the mean.
- Rule baseline `rules`: the first number is the amount, the word after the first `to`, `in` or `into` is `to`, and the first other word that is not a common function word is `from`. It fails on frames that name the target first (`how many feet in 3 miles`) and on units of more than one word.
- The model must beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `unit-phrases.model.ts`.

## Ship

`gpu-engine promote` writes `weights/unit-phrases.bin` and `src/weights.ts`. `npm run build` writes `dist/index.mjs`, which exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.
