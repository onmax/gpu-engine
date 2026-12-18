---
title: Bring your own data
description: Train on existing JSONL rows, split by group, lock data files, regenerate generated sets, and replace a test set.
navigation.order: 7
icon: i-lucide-file-input
---

`gpu-engine new` starts with seeded generators. Use this guide to train on rows from logs, exports, or written examples. See [Data and splits](/docs/build/data-and-splits) for the full schema and checks.

## Where rows live

```txt
data/train/*.jsonl   what the model learns from
data/dev/*.jsonl     what the loop tunes against, as often as you like
data/test/*.jsonl    sealed: only `promote` reads it, once per promotion
```

`sets` in the eval file points at these folders with `test` in `sealed(...)`. Each split needs at least one file (`DATA_SET_MISSING`) and `data.minSize` rows per file (`DATA_SET_TOO_SMALL`). Each file is one named set: `data/dev/main.jsonl` and `data/dev/support.jsonl` score as two columns, and dev score is their mean.

## Row format

One JSON object per line:

```json
{
  "input": "Ana bought 3 pens",
  "gold": ["other", "other", "count", "item"],
  "group": "shop-receipts",
  "vocab": ["Ana"]
}
```

See [Data and splits](/docs/build/data-and-splits) for all fields (`input`, `gold`, `expect`, `group`, `vocab`) and `retrieve` `table` rules:

- For `tag` and flags, count tokens with `tokenize` from `gpu-engine`, not spaces (`"3.5kg"` is four tokens: `3`, `.`, `5`, `kg`). Labels past `input.max` are checked, then dropped.
- Wrong shapes fail with `DATA_ROW_INVALID`; unknown labels fail with `DATA_LABEL_UNKNOWN` (files and counts only, never rows).
- For `retrieve`, set `table` to a JSONL file of `{ "id": "...", "text": "..." }` rows outside split folders (such as `data/table.jsonl`).

## Without generators

Write your files and drop `generate` (or omit written splits):

```ts
data: defineDataset<Result>({
  seed: 1,
  minSize: { train: 600, dev: 120, test: 120 },
}),
```

`seed` stays required. Generators write only into empty folders, so you can mix generated `train` with real `dev` and `test`.

Keep scripts that write `data/test/` outside the package, or delete them after running. Level 1 scans fail `doctor` and `loop` if package code names `data/test` (`DATA_TEST_READ`) outside `sealed(...)`.

## Splitting

Split by group, not by row. Put the source (frame, user, site, time window) in `group` so `DATA_GROUP_SHARED` prevents memorising shared sources.

- **Logs.** Split by time (earlier in `train`, later in `dev`, latest in `test`).
- **Unseen words.** List names or terms in `vocab` per split (`DATA_VOCAB_SHARED`).
- **Duplicates.** Drop duplicates first; shared normalised inputs fail with `DATA_SPLIT_OVERLAP`.
- **Baseline.** Add plain rules in `baselines` so dev tables show if the model beats them.

Checks inspect `data/test/` through digests, never text, without counting a read ([Reads and digests](/docs/build/data-and-splits#reads-and-digests)).

## Locking and changing data

The first passing `loop` locks every split (and `table`) in `data.lock.json`. Commit it with your data. Later edits fail with `DATA_HASH_CHANGED`. For intentional hand-written edits, delete that set's entry and run `loop` (never to hide a change).

### Changing generated data

After you edit a `train` or `dev` generator, `loop` stops with `DATA_GENERATOR_CHANGED`. Accept the change with:

```sh
npx gpu-engine loop --regenerate train --log "<the data change>"   # or dev, or train,dev
```

This rewrites only the named generated files (`main.jsonl`), keeps other files, drops their lock entries, and trains. Put hand-written rows in another file. Changing `dev` shifts scores and can fail old floors.

### Replacing the test set

`--regenerate test` is refused. To replace `test` (or if it was seen):

1. Write new rows in new groups without seeing model errors.
2. Replace `data/test/`, delete `test` from `data.lock.json`, and run `loop`.
3. Note in `SPEC.md` that the old set was retired and why (scores do not compare).

Remove `generate.test` before `promote --seal` (`SEAL_GENERATOR_FOUND`).
