# NEW_MODEL_NAME spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a request for one dish and return the id of its row in `data/table.jsonl`.

| Input                        | Result        |
| ---------------------------- | ------------- |
| `I want now tomato soup`     | `tomato-soup` |
| `give me apple pie again`    | `apple-pie`   |
| `some fried rice please too` | `fried-rice`  |

The model is a `retrieve` head: one tower encodes the request and every table row, and the score of a row is the dot product of the two. `run` returns every row ranked; `src/decode.ts` keeps the best row's id.

## Data

`data/table.jsonl` holds the rows, one `{ "id", "text" }` per line. It is an input, not a split, and its hash is locked like the sets. The build copies it into `src/table.ts` for the shipped entry.

`NEW_MODEL_NAME.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train, dev and the sealed test set. Each set uses its own sentence frames, recorded as the row's `group`, and its own filler words, recorded as the row's `vocab`, so the data checks prove that dev and test ask in ways the model never trained on.

## Judged by

- Metric: 1 when the best row is the row asked for, else 0. The set score is the mean (recall at 1).
- Rule baseline `overlap`: the row sharing the most words with the request.
- The model must beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `NEW_MODEL_NAME.model.ts`.

## Ship

`gpu-engine promote` writes `weights/NEW_MODEL_NAME.bin` and `src/weights.ts`. `npm run build` writes `src/table.ts` from the eval's table, `dist/index.mjs` and its types, `dist/index.d.mts`; the module exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.
