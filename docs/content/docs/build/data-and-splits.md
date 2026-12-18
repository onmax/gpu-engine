---
title: Data and splits
description: Reference for train, dev and sealed test splits, JSONL rows, retrieve tables, defineDataset, data.lock.json, data checks, and digests.
navigation.order: 2
icon: i-lucide-database
---

> [!NOTE]
> Written or teacher data with provenance and blind second labels are planned for a later version (SPEC section 6, no milestone assigned). Everything else works today. See [Status](/docs/start/status).

To train on rows you already have, see [Bring your own data](/docs/build/bring-your-own-data).

## Three data splits

| Split   | Folder        | Purpose                          |
| ------- | ------------- | -------------------------------- |
| `train` | `data/train/` | Optimizer learns from these rows |
| `dev`   | `data/dev/`   | `loop` scores here while tuning  |
| `test`  | `data/test/`  | Sealed; only `promote` reads it  |

Tuning on your reported split fits it instead of generalising. Split logs by time (train earlier, test newest).

## Declaring set paths

In `<name>.eval.ts`, `sets` points each split into its folder and wraps `test` in `sealed(...)`:

```ts
import { sealed } from 'gpu-engine'
import type { EvalSets } from 'gpu-engine'

const sets: EvalSets = {
  train: 'data/train/*.jsonl',
  dev: 'data/dev/*.jsonl',
  test: sealed('data/test/*.jsonl'),
}
```

`defineEval` throws `DEFINE_SET_FOLDER` if a set leaves its folder, `table` sits inside a split folder, a path has `.`, `..`, or empty segments (`data/train/../test/*.jsonl`), or wildcards (`*`, `?`) sit outside the file name:

```txt
DEFINE_SET_FOLDER: sets.dev is 'data/test/*.jsonl', expected a path inside 'data/dev/' without '.', '..' or empty segments
```

Each `.jsonl` file becomes one named set in score tables (file name without `.jsonl`).

## JSONL row format

One JSON object per non-empty line:

```txt
{ "input": text | { text, flags }, "gold": tags[] | label | number[] | rowId[], "expect"?: result, "group"?: string, "vocab"?: string[] }
```

| Field    | Format                                                                                                                                                                               |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `input`  | String, or `{ text, flags }` with one boolean per `tokenize(text)` token per flag (before `input.max`).                                                                              |
| `gold`   | `tag`: one label per token (past `input.max` dropped). `pooled` class: one label. `pooled` values: `head.outputs` finite numbers. `retrieve`: non-empty unique `eval.table` row ids. |
| `expect` | Optional reference when different from `decode(gold, input)`.                                                                                                                        |
| `group`  | Optional key (schema, domain, site, time window) unique per split.                                                                                                                   |
| `vocab`  | Optional words unique per split.                                                                                                                                                     |

Plain `group` and `vocab` fields let the harness check test separation without running package code on test rows.

## Retrieve table

`retrieve` scores against `eval.table`, a JSONL file of `{ "id": string, "text": string }` rows outside split folders (such as `data/table.jsonl`). It is an input, not a split, so split checks ignore it. Missing or empty tables fail with `DATA_SET_MISSING`; bad JSON, empty or non-string `id`, non-string `text`, or duplicate `id` fails with `DATA_ROW_INVALID`. `data.lock.json` locks it under `table`, and `loadProject` reads it automatically.

## `defineDataset`

```ts
import { defineDataset } from 'gpu-engine'

const data = defineDataset({
  seed: 1,
  minSize: { train: 2_000, dev: 300, test: 300 },
})
```

| Field      | Meaning                                                          |
| ---------- | ---------------------------------------------------------------- |
| `seed`     | Base seed for generators                                         |
| `minSize`  | Minimum rows per file in `train`, `dev`, and `test`              |
| `generate` | Optional `{ train?, dev?, test? }`, each `(random) => Example[]` |

## Generate, check and record

`loop`, `promote`, and `promote --seal` run four steps:

1. **Generate.** `loop --regenerate train`, `dev`, or `train,dev` rewrites those generated files (keeping other files) and drops their lock entries. For any declared generator with an empty folder, `generate.<set>(random)` runs with mulberry32 seeded by `(seed + j * 2654435769) mod 2^32` (`j` = 0 train, 1 dev, 2 test), writing `JSON.stringify(example)` per line (`*` to `main`, `?` to `0`). Non-empty folders stay untouched; exclusive writes never overwrite existing files (especially `data/test/`). Writing `test` reads nothing. Remove `generate.test` before `promote --seal` (`SEAL_GENERATOR_FOUND`).
2. **Compare.** Re-runs `train` and `dev` generators in memory; mismatches exit 1 with `DATA_GENERATOR_CHANGED` (accept with `loop --regenerate`). Put hand-written rows in another file. The `test` generator never re-runs.
3. **Check.** Runs every check below (`minSize.<set>` per file).
4. **Record.** Locks unlocked splits and `table` in `data.lock.json`.

```json [data.lock.json]
{
  "train": { "files": { "data/train/main.jsonl": { "sha256": "<64 hex>", "examples": 48 } } },
  "dev": { "files": { "data/dev/main.jsonl": { "sha256": "<64 hex>", "examples": 16 } } },
  "test": {
    "files": { "data/test/main.jsonl": { "sha256": "<64 hex>", "examples": 16 } },
    "fingerprints": { "inputs": ["<16 hex>"], "groups": ["<16 hex>"], "vocabulary": ["<16 hex>"] }
  }
}
```

- `retrieve` locks `"table"` with `{ sha256, examples }`.
- At level 3 (`promote --seal`), `test` lists `.enc` files with each replaced file's `plaintext` SHA-256 and keeps `fingerprints` ([Level 3 sealing](/docs/build/evaluate-and-promote#level-3-sealing)).
- Only `loop --regenerate` clears entries; other edits fail with `DATA_HASH_CHANGED`. For intentional edits, delete that split's entry and rerun (replacing `test` makes promoted scores incomparable).
- Matching test hashes reuse locked counts and fingerprints; train and dev recompute each run.
- `gpu-engine doctor` skips generators and never writes `data.lock.json`.

## Data checks

| Check                                        | When                                             | Code                     |
| -------------------------------------------- | ------------------------------------------------ | ------------------------ |
| Splits and `eval.table` have files           | `loop`, `promote`, `doctor`                      | `DATA_SET_MISSING`       |
| Files meet `minSize`                         | Before training                                  | `DATA_SET_TOO_SMALL`     |
| Rows fit `{ input, gold }` or `{ id, text }` | Before training (test gold at `promote`)         | `DATA_ROW_INVALID`       |
| Gold labels or row ids exist                 | Train and dev before training; test at `promote` | `DATA_LABEL_UNKNOWN`     |
| No normalised input shared                   | Before training                                  | `DATA_SPLIT_OVERLAP`     |
| No `group` shared                            | Before training                                  | `DATA_GROUP_SHARED`      |
| No `vocab` word shared                       | Before training                                  | `DATA_VOCAB_SHARED`      |
| Files match `data.lock.json`                 | Every run                                        | `DATA_HASH_CHANGED`      |
| Train and dev match generators               | `loop`, `promote`, `promote --seal`              | `DATA_GENERATOR_CHANGED` |
| Only `promote` reads or names `data/test/`   | Every run                                        | `DATA_TEST_READ`         |
| No output, log, or callback prints test data | `promote` and `tries.jsonl`                      | `DATA_TEST_PRINTED`      |

Diagnostics report files and counts only, never example text ([Diagnostics](/docs/reference/diagnostics)).

## Reads and digests

Test access has two operations:

- **Read (`kind: "examples"`).** Decodes test rows for scoring. Only `promote` (without `--verify`) can read; each read increments `reads.jsonl` and `MODEL_CARD.md`.
- **Digest (`kind: "digest"`).** Opens test files inside `src/harness/sealed.ts` and returns only SHA-256 hashes, row counts, invalid-row counts, and fingerprints. At level 3, hashes `.enc` bytes without decrypting or a key. Any command (`loop`, `doctor`, `promote --verify`) may request one. No text, label, or score leaves the guard; no user code runs.

A fingerprint is the first 16 lowercase hex chars of `SHA-256(normalize(text))` (lowercase, collapse whitespace to one space, trim).

Limit: fingerprints act as a membership oracle (hash a guessed input, group, or `vocab` word to check `data.lock.json`), even at level 3. They never reveal unguessed rows. See [Enforcement levels](/docs/build/evaluate-and-promote#enforcement-levels).
