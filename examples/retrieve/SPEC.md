# command-lookup spec

This file is the source of truth for this model. A change to what it does lands here first, then in the eval, then in the model or the data.

## Task

Read a request for one application command, as a person types it into a command palette, and return the id of its row in `data/table.jsonl`.

| Input                          | Result          |
| ------------------------------ | --------------- |
| `help me make doc maybe`       | `new-document`  |
| `where is later wipe timeline` | `clear-history` |
| `soon theme dark switch`       | `dark-mode`     |
| `where is maybe list hisstory` | `show-history`  |

The model is a `retrieve` head: one tower encodes the request and every table row, and the score of a row is the dot product of the two. `run` returns every row ranked; `src/decode.ts` keeps the best row's id.

## Data

`data/table.jsonl` holds 62 commands, one `{ "id", "text" }` per line, such as `toggle dark mode`, `new document` and `export as pdf`. It is an input, not a split, and its hash is locked like the sets. The build copies it into `src/table.ts` for the shipped entry.

`command-lookup.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train (2,400 rows), dev (300) and the sealed test set (300). Each request names one command, picked uniformly:

- Paraphrase. Three times in ten, a command with an alias in `paraphrases.ts` is asked for by that alias (`log off` for `sign out`). Otherwise each word of the command is swapped half the time for one of its synonyms in `paraphrases.ts` (`wipe` for `clear`, `timeline` for `history`). No synonym or alias word is a word of the table, so only a model that learned them from train can match them.
- Word order. A fifth of the requests say the command's words in reverse order.
- Typos. A quarter of the requests have one slip in a word of five letters or more: a letter dropped, doubled, or swapped with the next.
- Frames. Each set wraps the request in sentence frames of its own, such as `how do I {request}` for train and `help me {request}` for dev, recorded as the row's `group`. No frame is shared between sets.
- Filler. Each request carries one filler word from its set's own list (`now`, `again` in train; `soon`, `maybe` in dev), recorded as the row's `vocab`, so the data checks prove dev and test add words the model never saw.

The synonyms and aliases are shared by every set: they are the vocabulary the model has to learn. Dev and test are new combinations of them, in new frames, with new filler words and new typos.

## Judged by

- Metric: 1 when the best row is the row asked for, else 0. The set score is the mean (recall at 1).
- Rule baseline `overlap`: the row sharing the most words with the request, the first in the table on a tie. It misses every synonym, alias and typo.
- The model must beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `command-lookup.model.ts`.

## Ship

`gpu-engine promote` writes `weights/command-lookup.bin` and `src/weights.ts`. `npm run build` writes `src/table.ts` from the eval's table, `dist/index.mjs` and its types, `dist/index.d.mts`; the module exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.
