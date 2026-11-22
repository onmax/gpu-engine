---
title: Bring your own data
description: Train on rows you already have, from JSONL rows and splits by group to the data lock, regenerating generated sets and replacing the test set.
navigation.order: 7
icon: i-lucide-file-input
---

A package from `gpu-engine new` generates its three sets from seeded generators in the eval file. This page is for rows you already have: logs, a labelled export, sentences you wrote. [Data and splits](/docs/build/data-and-splits) is the reference for the data step.

## Where rows live

```txt
data/train/*.jsonl   what the model learns from
data/dev/*.jsonl     what the loop tunes against, as often as you like
data/test/*.jsonl    sealed: only `promote` reads it, once per promotion
```

The eval file points at them with `sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') }`. Every set needs at least one file (`DATA_SET_MISSING`). One file is one named set: `data/dev/main.jsonl` and `data/dev/support.jsonl` are two dev sets, scored in two columns of every table, and the dev score is their mean. `data.minSize` is the least number of rows in each file (`DATA_SET_TOO_SMALL`).

## A row

One JSON object per line:

```json
{
  "input": "Ana bought 3 pens",
  "gold": ["other", "other", "count", "item"],
  "group": "shop-receipts",
  "vocab": ["Ana"]
}
```

| Field    | Required | What it holds                                                                                                            |
| -------- | -------- | ------------------------------------------------------------------------------------------------------------------------ |
| `input`  | yes      | The text, or `{ "text": "...", "flags": { "<name>": [true, false, ...] } }` when the model declares `features.flag` rows |
| `gold`   | yes      | The right answer in the shape of the head (below)                                                                        |
| `expect` | no       | The decoded result to score against, when it is not `decode(gold)`                                                       |
| `group`  | no       | Where the row came from: a source, a site, a sentence frame, a time window. No two sets may share one                    |
| `vocab`  | no       | Words no two sets may share, such as the item names when the test items must be unseen                                   |

`gold` by head:

| Head                    | `gold`                                                                           |
| ----------------------- | -------------------------------------------------------------------------------- |
| `tag`                   | One label per token of `tokenize(input)`, every label one of the head's `labels` |
| `pooled` with `labels`  | One label                                                                        |
| `pooled` with `outputs` | An array of `outputs` finite numbers                                             |
| `retrieve`              | An array of at least one table row id, no repeats, the best row first            |

A `tag` row needs as many labels as the tokenizer gives tokens, so count them with the tokenizer, not by splitting on spaces. `tokenize` from `gpu-engine` splits text into runs of letters, runs of digits and each other character that is not a space: `"3.5kg"` is four tokens, `3`, `.`, `5` and `kg`. A flag list has one boolean per token the same way. Labels for tokens past `input.max` are checked and then dropped with their tokens.

A row of the wrong shape is `DATA_ROW_INVALID`, and a label the head does not have is `DATA_LABEL_UNKNOWN`. Both name the file and the count of rows, never a row.

A `retrieve` head also needs the table it ranks: `table` in the eval file names a JSONL file of `{ "id": "...", "text": "..." }` rows outside the set folders, such as `data/table.jsonl`. Every gold id in train and dev must name one of its rows.

## Without generators

Write the files, then leave the sets you wrote out of `generate`, or drop `generate`:

```ts
data: defineDataset<Result>({
  seed: 1,
  minSize: { train: 600, dev: 120, test: 120 },
}),
```

`seed` stays required, and seeds the generators you keep. A set with a generator is generated only into an empty folder, so a mix works: generate train, and write dev and test from real rows.

Keep a conversion script that writes the test set outside the package, or delete it once it ran. The level 1 scan fails `doctor` and `loop` on any code file in the package that names the test folder (`DATA_TEST_READ`); only the `sealed(...)` call in the eval file may.

## Splitting

Split by group, not by row. If dev and test hold rows from the sources train learned, such as the same sentence frames, the same users or the same week, a model that memorised those sources scores well and generalises to nothing. Give each set its own groups, and declare them in `group` so the check holds you to it (`DATA_GROUP_SHARED`).

- Logs over time: split by time. Train on the earlier windows, dev on a later one, test on the latest, with the window as `group`.
- Words the model must handle without having seen them, such as names or product words: list them in `vocab`, give each set its own, and `DATA_VOCAB_SHARED` catches a word that leaked across sets.
- The same input in two sets, after lowercasing and collapsing whitespace, is `DATA_SPLIT_OVERLAP`. Drop duplicates before you split.
- Write a rule baseline in `baselines` that a plain heuristic would reach. A model that does not beat it on dev is not worth its bytes.

The checks read the test set through a digest of hashes, counts and fingerprints, never its text, so they run on every `loop` without counting a read ([Reads and digests](/docs/build/data-and-splits#reads-and-digests)).

## The lock

The first `loop` whose checks all pass records each set in `data.lock.json`: every file's SHA-256 and row count, and the test set's fingerprints. A retrieve table gets an entry under `table`. Commit the lock with the data.

From then on a changed, added or removed file is `DATA_HASH_CHANGED` on every command, and nothing trains. To accept a change you made by hand, delete that set's entry from `data.lock.json` and run `loop`; the change then shows in the diff. Never delete an entry to hide a change.

## Changing generated data

A generator writes only into an empty folder, so `loop` runs the train and dev generators again in memory and compares their output with the generated file (`main.jsonl`). After you edit one, `loop` stops with `DATA_GENERATOR_CHANGED`. Accept the edit with:

```sh
npx gpu-engine loop --regenerate train --log "<the data change>"   # or dev, or train,dev
```

It rewrites the generated file of each named set (the folder's other files stay), drops their lock entries and trains, and the data step records the new hashes. A changed dev set moves every dev score, so compare tries only within one dev set; a promoted floor measured on the old dev set may now fail. Rows you write by hand go in another file of the set, never in the generated one.

## Changing the test set

The test set is never regenerated, and `--regenerate test` is refused. Changing it means a new test set:

1. Write new rows in new groups, by someone or something that has not seen the model's errors.
2. Replace the files, delete the `test` entry from `data.lock.json`, and run `loop` to record it.
3. Say in the package's `SPEC.md` that the earlier set was retired and why. Scores on the two sets do not compare.

Do the same when the test set was seen. Before `promote --seal` turns on level 3, remove the test generator: with it and `seed`, anyone could rebuild the sealed rows (`SEAL_GENERATOR_FOUND`).

Source: SPEC sections 6, 7 and 11.
