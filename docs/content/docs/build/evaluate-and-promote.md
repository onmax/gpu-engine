---
title: Evaluate and promote
description: Write defineEval, score models against baselines and the gate, promote once on the sealed test set, and enable level 3 sealing.
navigation.order: 4
icon: i-lucide-shield-check
---

## The eval file

Each package holds one `<name>.model.ts` and one `<name>.eval.ts`. `defineEval` has no hidden defaults:

```ts [my-model.eval.ts]
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { ModelOutput } from 'gpu-engine'
import model from './my-model.model.ts'

type Tags = ModelOutput<typeof model>

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Tags>({ seed: 1, minSize: { train: 2_000, dev: 300, test: 300 } }),
  train: { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
  metric: (pred, gold) => (pred.length === gold.length && pred.every((tag, i) => tag === gold[i]) ? 1 : 0),
  baselines: { rules: (input) => tokenize(input).map((): Tags[number] => 'none') },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
})
```

Pass `model` first so TypeScript needs no type arguments. Write `decode` before `metric` so `metric` and `baselines` infer its return type, or the head output when `decode` is omitted.

| Field       | Purpose                                                                                                                           |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `sets`      | `train`, `dev` and `sealed(...)` `test` globs ([Data and splits](/docs/build/data-and-splits#declaring-set-paths))                |
| `data`      | `defineDataset({ seed, minSize, generate? })`                                                                                     |
| `train`     | Explicit `TrainOptions`, plus `negatives` for `retrieve` ([Train and tune](/docs/build/train-and-tune#explicit-training-options)) |
| `decode`    | Optional `(raw, input) => Output`                                                                                                 |
| `metric`    | `(pred, gold) => number`, higher is better                                                                                        |
| `baselines` | Named `(input) => Output` functions                                                                                               |
| `gate`      | `{ floors: 'promoted', noise }`                                                                                                   |
| `parity`    | `{ tolerance }` max CPU vs WGSL logit gap                                                                                         |
| `ship`      | Optional `{ brotliBytes, files }`                                                                                                 |
| `table`     | `retrieve` only: `{ id, text }` JSONL outside set folders                                                                         |

`defineEval` checks every field at define time and throws a `DEFINE_*` error on bad input. See [Diagnostics](/docs/reference/diagnostics) for every code and fix.

## Score tables

Each `.jsonl` file is one column without `.jsonl`, and each row is `model`, a baseline, or `oracle`. The reference is `row.expect` when present, or `decode(row.gold, row.input)` (raw gold without `decode`).

`model` runs quantized CPU weights and never scores float weights when `quant` is set. `oracle` scores `decode(gold, input)` to show the ceiling your decode allows. For `retrieve`, table rows encode once per call, and gold ids map to a perfect `RetrieveMatch[]` ranking (gold rows at `1` in order, the rest at `0` in table order). Each cell is a mean, and `devScore` averages model dev sets.

## The gate

`gate.json` holds `{ level, promoted }`. Without it, a package defaults to level 2 with `promoted: null`, and bad JSON throws `GATE_FILE_INVALID`. After promotion, `promoted` stores `{ at, commit, weights, definition, dev, test }`.

| Rule        | Passes when                                                     | Code                     |
| ----------- | --------------------------------------------------------------- | ------------------------ |
| Floor       | `model >= promoted - gate.noise` per set (passes if unpromoted) | `GATE_FLOOR_FAILED`      |
| Missing set | Every previously promoted set is scored                         | `GATE_FLOOR_FAILED`      |
| Bytes       | Candidate Brotli (quality 11) `<= budgets.brotliBytes`          | `BUDGET_BYTES_EXCEEDED`  |
| Compute     | `macsPerToken <= budgets.macsPerToken`                          | `DEFINE_BUDGET_EXCEEDED` |
| Data        | Files match `data.lock.json`                                    | `DATA_HASH_CHANGED`      |

`loop` gates dev, and `promote` gates dev and test. Floor lines print `seed spread` next to `noise`.

## Promoting a candidate

```sh
gpu-engine promote
```

Promotes `.gpu-engine/candidate.bin` once without training. Always read reported scores from `report.json`, `MODEL_CARD.md` or `RESULTS.md`, never from memory.

1. At level 3 or with `.enc` files, checks `CI=true` (`PROMOTE_OUTSIDE_CI`) and 64-hex `GPU_ENGINE_TEST_KEY` (`SEAL_KEY_MISSING`, `SEAL_KEY_INVALID`). Runs the level 1 scan, checks candidate freshness (`PROMOTE_CANDIDATE_MISSING`, `PROMOTE_CANDIDATE_STALE`) and runs the data step.
2. Scores dev and checks dev floors, budgets and hashes. Any failure exits 1 with zero test reads.
3. Reads `data/test/` once through `src/harness/sealed.ts`, logging an `examples` row in `reads.jsonl`. At level 3 it decrypts `.enc` files in memory, and failed decryption logs `outcome: 'failed'` with `SEAL_KEY_INVALID`. Bad test gold fails with `DATA_ROW_INVALID` or `DATA_LABEL_UNKNOWN` naming only the set and count.
4. Scores test with `console`, `stdout`, `stderr`, `process._rawDebug` and `node:fs` writes to descriptors 1 and 2 replaced before the package's code loads and muted from the test read on, until exit (catching deferred output too; `runPromote` restores them on return). Any write fails with `DATA_TEST_PRINTED`. Any error drops its message and fails with `PROMOTE_SCORE_FAILED`.
5. Checks dev and test gates, writing nothing and exiting 1 on failure while keeping the read counted. Scans outgoing strings for 8+ char normalised test inputs (`DATA_TEST_PRINTED`).
6. On a pass, writes `weights/<name>.bin`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md` and `RESULTS.md` via temp files in `.gpu-engine/`, renaming `report.json` last ([Parity and ship](/docs/build/parity-and-ship)).
7. After any read, scans those six files plus `reads.jsonl` and `tries.jsonl`. It strips any log line with a test input, resets other files to git `HEAD` (or deletes new ones), and exits 1 with `DATA_TEST_PRINTED` on any hit.

`gpu-engine promote --scan` runs step 7 in a fresh process without importing package code, using `data.lock.json` at `HEAD`. It requires `CI` and the key at level 3, logs one `digest` row, fails with `PROMOTE_SCAN_FAILED` if no test file is locked, and exits 3 on repair or reset (0 when clean).

## Verifying a promotion in CI

```sh
gpu-engine promote --verify
```

Runs the CI gate without reading test rows or needing a level 3 key. It logs one `digest` row in `reads.jsonl` and exits 1 on failure. It checks the level 1 scan, `report.json`, data checks and locked hashes (or `.enc` `plaintext` hashes), model and weights hashes, exact dev re-score, `gate.json`, budgets and dev floors, `reads.jsonl` count, and byte-identical `MODEL_CARD.md`, `RESULTS.md` and `src/weights.ts` (`VERIFY_*`, `DATA_*`, `WEIGHTS_DEFINITION_MISMATCH` and gate codes; see [Diagnostics](/docs/reference/diagnostics)). Because it never reads `data/test/`, editing `report.json`, `gate.json` and generated files together shows only in git history.

## The sealed test set (invariants)

SPEC section 8, verbatim:

- Only `promote` MAY read test data. A read is decoding examples (section 7, Reads and digests).
- No function the package supplies MAY be called with a test row outside `promote`. Generators that write the test set produce rows and read none.
- Any command MAY take a digest of the test set: hashes, counts and fingerprints only, never text.
- The loop and the tries log MUST record dev scores only.
- Test cases and test failures MUST NOT be printed or written to any file.
- Every read of the test set MUST be counted, and the count MUST be reported.
- Reports and comparison tools MUST NOT sample test cases.
- Data files MUST be hashed, and the gate MUST fail when a hash changes.
- At level 3 the test set MUST NOT exist in plaintext in the working tree, decrypted rows MUST stay in memory, and the key MUST NOT be printed or written inside the working tree.
- At level 3 the eval file MUST NOT declare a test generator: a generator and its seed rebuild the sealed rows without the key.

## Enforcement levels

| Level | Name                | Mechanism                                                                             | Default               |
| ----- | ------------------- | ------------------------------------------------------------------------------------- | --------------------- |
| 1     | Convention and lint | Static scan rejects `data/test` except `sealed('data/test/...')` in `*.eval.ts`       | Yes                   |
| 2     | Counted reads       | Guard logs accesses to `reads.jsonl`; count goes in `report.json` and `MODEL_CARD.md` | Yes                   |
| 3     | Out of reach        | AES-256-GCM `.enc` files, plaintext deleted, CI-only key and `promote`                | No (`promote --seal`) |

- `src/harness/io.ts` resolves `..` and symlinks and throws `DATA_TEST_READ` on `data/test/`. Only `src/harness/sealed.ts` opens test files.
- Level 1 scans code files (`.ts`, `.mts`, `.cts`, `.tsx`, `.js`, `.mjs`, `.cjs`, `.jsx`, `.vue`, `.svelte` outside `node_modules`, `dist`, `.git`, `.gpu-engine`) for `data/test` or `'data', 'test'` in `loop`, `promote`, `promote --verify` and `doctor`.
- Level 2 logs `{ at, kind, command, commit, files, examples, outcome }` to `reads.jsonl`. Only `kind: "examples"` counts as a read, and `readSealed` allows only `promote` without `--verify`.

### Level 3 sealing

Levels 1 and 2 cannot stop direct reads of `data/test/`. Seal once the test set is final:

```sh
gpu-engine promote --seal --key-out ~/secrets/my-model.key
```

The default key path is `~/.gpu-engine/keys/<model name>.key`, and `--key-out` resolves against the package folder. `promote --seal`:

1. Refuses with `SEAL_GENERATOR_FOUND` while `generate.test` exists (remove or move it outside the package; test files stay) and `SEAL_REFUSED` if already level 3, if `.enc` or `.github/workflows/promote.yml` exists, or if the key path exists or sits inside the package or git tree.
2. Runs the data step (logging a `digest` row), writes a 256-bit key as 64 lowercase hex chars plus newline (mode `0600`, never printed), and encrypts test files with AES-256-GCM to `<file>.enc` (`GPUESEAL` + 12-byte nonce + ciphertext + 16-byte tag, relative path as AAD; logs a `digest` row).
3. Updates `data.lock.json` with sealed SHA-256, counts, `plaintext` SHA-256 and existing fingerprints, sets `"level": 3` in `gate.json`, writes `.github/workflows/promote.yml`, deletes plaintext test files, and warns with `SEAL_HISTORY_PLAINTEXT` (exit 0) if git history holds plaintext test files (purge history or replace the test set).

```sh
gh secret set GPU_ENGINE_TEST_KEY < ~/secrets/my-model.key
```

Keep an offline copy agents cannot read, delete local key files (a lost key loses the test set), and commit `data/test/*.enc`, `data.lock.json`, `gate.json` and `.github/workflows/promote.yml`.

Local commands (`loop`, `loop --fail`, `doctor`, `inspect`, `parity`, `promote --verify`) run without the key. Restoring plaintext triggers `DATA_HASH_CHANGED`. At level 3, `doctor` checks for no plaintext (`SEAL_PLAINTEXT_FOUND`), sealed lock entries (`SEAL_LOCK_INVALID`), `.github/workflows/promote.yml` naming `GPU_ENGINE_TEST_KEY`, `promote` and `promote --scan` (`SEAL_WORKFLOW_MISSING`), and no `generate.test` (`SEAL_GENERATOR_FOUND`).

Trigger `.github/workflows/promote.yml` (`workflow_dispatch`) to promote in CI. It runs `loop --log "promote workflow"`, `promote` and `promote --scan` with `GPU_ENGINE_TEST_KEY` and commits changes back even on failure or repair so reads stay counted. In a monorepo, move the workflow to the repo root and set the working directory. Reading `.enc` always records level 3.

**Limits.** `CI=true` is a convention, and the key is the real guarantee. Lock fingerprints remain a membership oracle, and direct file or socket writes during scoring are not muted. Level 3 assumes reviewed eval and imported code, no plaintext in git history, and no remaining test generator.
