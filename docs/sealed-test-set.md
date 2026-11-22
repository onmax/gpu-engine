# The sealed test set

A model package keeps three sets: `data/train/`, `data/dev/` and `data/test/`. The loop tunes against dev as often as it likes. The test set measures the model once per promotion, and it only measures anything while nothing has been tuned against it. SPEC.md sections 7 and 8 hold the rules; this page is the walkthrough.

## The three levels

| Level | What stops a read of the test set                                                         | On by default |
| ----- | ----------------------------------------------------------------------------------------- | ------------- |
| 1     | `doctor` and `loop` fail on code that names `data/test`, except `sealed('data/test/...')` | yes           |
| 2     | Every read is appended to `reads.jsonl`, and the count is in the report and the card      | yes           |
| 3     | The test set is encrypted in the repository and only CI holds the key                     | no            |

Levels 1 and 2 catch an honest mistake and make every read visible. They do not stop an agent that opens `data/test/main.jsonl` with `cat`. Level 3 does: once it is on, the working tree holds no plaintext test file and no key.

Level 3 trusts three things, and [What level 3 does not cover](#what-level-3-does-not-cover) says what happens when one fails: the eval file and everything it imports were reviewed before the promote workflow runs, since that code scores the decrypted rows in CI; no plaintext test file was ever committed, since git history keeps it; and nothing left in the package can rebuild the rows, which is why the test generator must go before the seal.

## Turning on level 3

Seal after the test set is final. If the eval file generates the test set, remove `test` from `defineDataset({ generate })` first, or move that generator to a script outside the package. The test set it wrote stays in `data/test/`, but with the generator and `data.seed` anyone could write the same rows again without the key, so `promote --seal` refuses while it is there (`SEAL_GENERATOR_FOUND`), and so does `doctor` on a sealed package. The train and dev generators can stay.

Then run it once per package:

```sh
gpu-engine promote --seal --key-out ~/secrets/my-model.key
```

Without `--key-out` the key goes to `~/.gpu-engine/keys/<model name>.key`. A key path inside the package or its git working tree is refused, and so is a path that exists.

The command:

1. runs the data step, so every check passes and `data.lock.json` holds the test set's hashes and fingerprints;
2. writes a new 256-bit key to the key file as 64 hex characters, with mode 0600, and never prints it;
3. encrypts each test file with AES-256-GCM to `data/test/<set>.jsonl.enc`;
4. records each sealed file in the lock with its SHA-256, its row count and the SHA-256 of the plaintext it replaced, and keeps the fingerprints;
5. sets `"level": 3` in `gate.json` and writes `.github/workflows/promote.yml`;
6. deletes the plaintext test files;
7. warns with `SEAL_HISTORY_PLAINTEXT` when git history still holds a plaintext test file (below).

Then store the key as a CI secret and remove it from the machine:

```sh
gh secret set GPU_ENGINE_TEST_KEY < ~/secrets/my-model.key
```

Keep one copy where no agent can read it, such as a password manager, and delete the key file from every machine an agent works on. A lost key loses the test set: nothing can decrypt it.

Commit `data/test/*.enc`, `data.lock.json`, `gate.json` and `.github/workflows/promote.yml`.

## Plaintext in git history

Sealing encrypts the files in the working tree. Any commit that already holds `data/test/main.jsonl` in plaintext still serves the rows to anyone with a clone, so `promote --seal` prints `SEAL_HISTORY_PLAINTEXT` with the number of files and commits. It checks every plaintext path the test folder ever held on any branch, files since renamed or deleted included. The seal stands; the history is the leak. Two ways out:

- Purge the files from every branch and tag, then force-push and replace every clone, fork and CI cache that has the old history:

  ```sh
  git filter-repo --invert-paths --path data/test/main.jsonl
  git push --force --all && git push --force --tags
  ```

  On a hosted repository, ask the host to drop cached views of the old commits too.

- Or treat the old rows as seen: write a new test set that was never committed in plaintext, seal it, and record in the model's SPEC.md that the earlier set was retired.

To avoid both, add `data/test/` to `.gitignore` until you seal, and seal before the first push.

## Working on a sealed package

Nothing changes for the loop. `loop`, `loop --fail`, `doctor`, `inspect`, `parity` and `promote --verify` run without the key:

- The guard's digest hashes the sealed files as they are stored and never decrypts them. Row counts and fingerprints come from the lock, so the overlap, group and vocabulary checks still compare every set with the test set.
- A plaintext file back in `data/test/` is not in the lock, so every command reports `DATA_HASH_CHANGED`, and `doctor` reports `SEAL_PLAINTEXT_FOUND`.
- `doctor` checks that the lock describes the sealed files (`SEAL_LOCK_INVALID`), that the promote workflow is there and runs `promote` and `promote --scan` (`SEAL_WORKFLOW_MISSING`) and that the eval file declares no test generator (`SEAL_GENERATOR_FOUND`).
- A report written before the seal still verifies: `promote --verify` and `doctor` compare its plaintext hashes with the `plaintext` field of each sealed file, and accept `gate.json` at level 3 over a report at level 2.

`promote` refuses outside CI. It checks, before it reads or prints anything:

| Condition                               | Code                 |
| --------------------------------------- | -------------------- |
| `CI` is not `true`                      | `PROMOTE_OUTSIDE_CI` |
| `GPU_ENGINE_TEST_KEY` is unset or empty | `SEAL_KEY_MISSING`   |
| The key is not 64 hex characters        | `SEAL_KEY_INVALID`   |
| The key does not decrypt a sealed file  | `SEAL_KEY_INVALID`   |

None of these messages quote the key or a test row. A key that does not decrypt is still a counted read with outcome `failed` in `reads.jsonl`.

## Promoting in CI

Run the `promote` workflow from the Actions tab (or `gh workflow run promote.yml --ref <branch>`). CI has no candidate, since `.gpu-engine/` is not committed, so the workflow:

1. installs the package;
2. runs `gpu-engine loop --log "promote workflow"`, which trains a candidate from the committed code and data;
3. runs `gpu-engine promote` with `GPU_ENGINE_TEST_KEY` from the secret. It decrypts the test set in memory, scores, gates, and on a pass writes the weights, `report.json`, `gate.json`, `MODEL_CARD.md` and `RESULTS.md`;
4. runs `gpu-engine promote --scan` with the key. In a process of its own, without importing the package's code, it scans every file the workflow commits for test inputs: a `reads.jsonl` or `tries.jsonl` line that holds one is removed, any other file that holds one goes back to its committed version. When it cannot open the test set it puts those files back and keeps only well-formed rows in `reads.jsonl`. It exits 0 when it found nothing and 3 after a repair or a reset;
5. commits what changed back to the branch, `reads.jsonl` and `tries.jsonl` included. It commits after a failed promote and after a scan that exited 3 too, so the read stays counted, and the job then fails. Any other scan exit code (a refusal, or a crash before the files were confirmed safe) commits nothing.

A promotion read from the sealed files writes level 3 into `report.json` and `gate.json`, even when `gate.json` was missing or said otherwise. The promoted weights are the ones CI trained. Pull the branch afterwards; `promote --verify` then passes locally without the key.

Every shell step runs under `set -euo pipefail`. When the model package is a folder inside a larger repository, move the workflow to the repository's `.github/workflows/` and add `defaults.run.working-directory` with the package folder.

## What level 3 does not cover

- `CI=true` is a convention. The key is the guarantee: whoever can read it can decrypt the test set. Keep it in the secret store only.
- The lock's fingerprints are a membership oracle. Someone who guesses a test input can hash it and find it in `data.lock.json`. Fingerprints never reveal an input nobody guessed.
- Level 3 assumes the eval file and everything it imports were reviewed before the workflow runs. Inside the CI job that code (metric, decode, baselines) runs on decrypted rows. `promote` mutes `console`, `process.stdout` and `process.stderr`, `process._rawDebug` and the `node:fs` writers on descriptors 1 and 2 from the read until the process exits, deferred output included, and fails with `DATA_TEST_PRINTED` on any attempt to print. An unhandled rejection or uncaught exception is counted and dropped unprinted (`PROMOTE_SCORE_FAILED`). `promote` and `promote --scan` remove test inputs the code wrote into the files the workflow commits. Code that opens another file, a socket or a child process is not stopped, so review changes to that code before you run the workflow.
- Plaintext test files committed before the seal stay readable in git history (Plaintext in git history, above).
- A test generator and `data.seed` rebuild the test rows without the key. `promote --seal` and `doctor` refuse a sealed package whose eval file still declares one (`SEAL_GENERATOR_FOUND`), but a copy of the generator kept anywhere else, such as a script in another folder or an old commit of the eval file, rebuilds them too. Delete it, or keep it where no agent reads.
- The train and dev generators stay and run in CI. They never see a test row, but a change to them is eval code like any other: review it before the workflow runs.
