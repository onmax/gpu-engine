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

`unit-phrases.eval.ts` generates three sets with a fixed seed the first time `gpu-engine loop` runs: train (4,800 rows in 38 frames), dev (600 rows in 13 frames) and the sealed test set (600 rows in 14 frames). Attempt 1 had 1,200, 300 and 300 rows. Every row carries `expect`, the result it should decode to.

- Groups are sentence frames, such as `how many {to} in {amount} {from}`. No frame is shared between sets: dev and test are written in frames the model never trained on.
- Each set has its own unit words, recorded in the row's `vocab`. Train converts metres, kilograms, litres and the like; dev and test use units the model never saw, so it has to find the units from the words around them: after a number, after `to`, `in` or `into`, after `how many`.
- Train only: half of its units and frame words (other than `to`, `in`, `into`, `how`, `many`, `much`) are made-up words, a made-up unit is one to three such words, and another quarter of those frame words become a frequent English word from a generic list that holds no unit word of any set. So a unit is found by its place, and a common word next to a unit is not part of it.
- Amounts are whole numbers, decimals such as `2.5` and thousands such as `1,500`. A fifth of the phrases whose frame starts with a word, not a slot, capitalize that word, and a quarter of all phrases end with `?`.

## Judged by

- Metric: 1 when `amount`, `from` and `to` all match `expect`, else 0. The set score is the mean.
- Rule baseline `rules`: the first number is the amount, the word after the first `to`, `in` or `into` is `to`, and the first other word that is not a common function word is `from`. It fails on frames that name the target first (`how many feet in 3 miles`) and on units of more than one word.
- The model must beat the baseline on dev before a promotion is worth it. The oracle row shows the ceiling the decode step allows.
- The gate: each set's score at least the promoted score minus `noise`, within the budgets in `unit-phrases.model.ts`.

## Ship

`gpu-engine promote` writes `weights/unit-phrases.bin` and `src/weights.ts`. `npm run build` writes `dist/index.mjs` and its types, `dist/index.d.mts`; the module exports `load({ backend, gpu? })`; `run(text)` returns `[error, result]` and never throws.

## Attempt 2

Attempt 1 was promoted once. Its tables, copied from `RESULTS.md` at that promotion:

| dev            | main (300) |
| -------------- | ---------- |
| model          | 0.953      |
| baseline rules | 0.527      |
| oracle         | 1.000      |

| test           | main (300) |
| -------------- | ---------- |
| model          | 0.530      |
| baseline rules | 0.713      |
| oracle         | 1.000      |

Why a second attempt: train had 14 sentence frames and dev and test 5 each. The model learned where a slot sits in the frames it saw rather than the cue words around the slot, so the dev score did not carry over to the test frames. With 5 frames per set, one frame the model fails moves a set's score by about 0.2, so the evaluation itself was noisy. Attempt 2 changes the data, not the measurement rules.

The protocol, in this order, each step its own commit:

1. This section, written before any data changes.
2. A fresh test set first. The attempt 1 test set has been read and is retired: its files are deleted, not moved or copied, and none of its rows go to another set. The new test frames (at least 12) and unit words are written by someone who sees only the Task section of this file and the generator conventions, never the model, the tries or the scores. That commit regenerates only the test set, removes `promoted` from `gate.json` (floors measured on retired data must not apply) and replaces the lock's test entry by the documented route: delete the entry and rerun. The test generator is never edited after that commit.
3. Train and dev get more frames (30 or more train, 12 or more dev), disjoint from each other and from test as before, and with the same kinds of variation as test by construction: slot order, units of one to three words, words before, between and after the slots, capitals and a trailing `?`. Then tuning on dev only, one change per try, each logged with `loop --log` and marked with `loop --mark`.
4. One `promote`, then `parity`, the build, `doctor` and `promote --verify`.
5. The repository README reports both attempts' test tables.

There is one promotion in attempt 2 and no third attempt. Both attempts' results are reported, whatever attempt 2 scores. `reads.jsonl` and `tries.jsonl` keep every attempt 1 row.

Disclosure: the test generator is code in this repository, and the worker who wrote the train and dev frames saw the test frames and unit words it holds (never the test rows). Train and dev frames were written from the kinds of variation listed in step 3; none copies a test frame, and the vocabulary check keeps their unit words apart.
