# note-kind spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a short note and say what kind it is: `question`, `request` or `statement`.

| Input                            | Result      |
| -------------------------------- | ----------- |
| `is the box ready`               | `question`  |
| `can you send the report?`       | `request`   |
| `I need you to fix the kettle`   | `request`   |
| `what a mess the folder is`      | `statement` |
| `nobody knows where the lamp is` | `statement` |

The model is a `pooled` head: one label for the whole note. `src/decode.ts` returns it as the result.

## Data

`note-kind.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train (1,200 rows), dev (240) and the sealed test set (240). Each row picks a label, then one of that set's template families. Each set has its own families, recorded as the row's `group`, and its own nouns, recorded as the row's `vocab`, so the data checks prove that dev and test hold frames and objects the model never trained on. The cue words (question words, `please`, `can you`, the verbs and the states) are shared by every set.

Many families break the surface rule on purpose: questions without a question mark (`is the box ready`), polite requests phrased as questions (`can you send the report?`), requests with no leading verb (`I need you to ...`), and statements that start with a question word (`what a mess ...`, `when I came back ...`). A family that ends in a question mark does so in a fixed share of its rows.

## Judged by

- Metric: 1 when the label is right, else 0. The set score is the mean.
- Rule baseline `rules`: a question mark or a leading question word is `question`; a leading verb or `please` is `request`; anything else is `statement`.
- The model must clearly beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `note-kind.model.ts`.

## Ship

`gpu-engine promote` writes `weights/note-kind.bin` and `src/weights.ts`. `npm run build` writes `dist/index.mjs`, which exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.
