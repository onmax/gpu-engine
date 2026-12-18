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

`gpu-engine promote` writes `weights/note-kind.bin` and `src/weights.ts`. `npm run build` writes `dist/index.mjs` and its types, `dist/index.d.mts`; the module exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.

## Tuning log

`tries.jsonl` and `reads.jsonl` do not line up one to one at the start, and this is why.

- `reads.jsonl` rows 2 to 10 are nine `loop` digests between 17:56:37 and 17:57:57 UTC on 2026-11-21, recorded on commit `f92b758`. That was the first tuning session. Row 1 is a `doctor` digest at 17:56:32, before the first `loop` generated the data, so it lists no test file.
- At `f92b758`, `loop` set a try's `status` only from `--status`, before its score was known, and `loop --mark` did not exist yet (it came in `0a51a52`). The tries of that session were logged unmarked.
- The tries log of that session was discarded and restarted. Its eight tries were replayed with `loop --log` and marked with `loop --mark` on commit `e73d5f6` between 18:05:36 and 18:05:55: the eight `tries.jsonl` rows, each after one `loop` digest in `reads.jsonl` rows 11 to 18. Nothing that trains or scores changed between the two commits, so the replayed runs give the scores the first runs gave.
- So the nine first `loop` runs have no `tries.jsonl` row. Nothing records which of the nine has no counterpart among the eight replayed ideas. Each took only a digest of the test set (hashes, counts and fingerprints); none is an `examples` read.

The one promotion (`reads.jsonl` row 20, the only `examples` row) passed its gate with a seed spread of 0.121 on dev against a gate noise of 0.030: seed 1 scored 0.921, seed 4 0.800 (`report.json`). The promoted dev score is the best of four seeds, so it overstates what a retrain with other seeds would give, and a next promotion can fall below its floors (0.921 minus 0.030 on dev) from seed noise alone. Test was 0.688 against the rule baseline's 0.521.
