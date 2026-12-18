---
title: Parity and ship
description: Check trainer, CPU and WebGPU parity, review generated release files, verify promotions in CI and run package ship checks.
navigation.order: 6
icon: i-lucide-package-check
---

The trainer, CPU runtime and WGSL runtime must agree within each model's `parity.tolerance`.

## Backend parity rules

| Pair                           | Requirement                                   | Where it runs                                    |
| ------------------------------ | --------------------------------------------- | ------------------------------------------------ |
| Trainer and CPU                | Bitwise identical via `forward`               | CI                                               |
| CPU and WGSL, software adapter | Same decode; logits within `parity.tolerance` | CI, Dawn (`webgpu`) over Mesa lavapipe           |
| CPU and WGSL, real GPU         | Same                                          | Local `gpu-engine parity` (`realGpu`)            |
| CPU and WGSL, real browser     | Same                                          | By hand in the [browser demo](#the-browser-demo) |

Running real browser parity in CI is an [open question](/docs/start/status#open-questions).

### Running `gpu-engine parity`

```sh
npm install --save-dev webgpu@^0.6.2
gpu-engine parity
```

On Linux without a GPU, install `mesa-vulkan-drivers` for lavapipe. Missing `webgpu`, load failure or no adapter exits 1 with `PARITY_ADAPTER_MISSING`.

`parity` checks `report.json` (`VERIFY_REPORT_INVALID`) and `weights/<name>.bin` SHA-256 (`VERIFY_WEIGHTS_CHANGED`), then runs every dev input plus four edge inputs: empty, 1 token, `input.max` and `input.max + 3`. It never reads `data/test/` or takes a digest. For `retrieve`, it scores against `eval.table`.

- **Trainer vs CPU.** `forward` on decoded weights must match `loadModel(weights, { backend: 'cpu' })` bit for bit with finite logits (`PARITY_TOLERANCE_EXCEEDED`).
- **CPU vs WGSL.** `loadModel(weights, { backend: 'webgpu', gpu })` must match `eval.decode(output, input)` or head output within `eval.parity.tolerance` (`PARITY_DECODE_DIFFERS`), with max logit gap at most `eval.parity.tolerance` (`PARITY_TOLERANCE_EXCEEDED`).

On pass, `parity` writes `parity.json` (`realGpu` is `"not run"` on software adapters, else the adapter summary; unchanged runs keep existing bytes) and updates `MODEL_CARD.md`. Both models are destroyed; failure writes nothing and exits 1.

## Library GPU tests (`pnpm test:gpu`)

`pnpm test:gpu` runs in CI on Ubuntu with Dawn over Mesa lavapipe and fails without an adapter. All results come from a software adapter (llvmpipe). Real GPU: not run. Real browser: not run.

- **Per-op (`test/gpu/*.test.ts`).** Every layer (`embed`, `conv`, `biScan`, `dense`) and head (`tag`, class and values `pooled` including 1-token, `retrieve` plus score step) matches CPU within `1e-5` on 1, 2 and max tokens ([Layer catalog](/docs/reference/layers)).
- **Whole-model (`test/gpu/model.test.ts`, `test/gpu/retrieve.test.ts`).** Matches CPU within `1e-3` on `tag` (50 inputs), `pooled` (20 per form), `retrieve` (30 inputs, 100 rows), 24 concurrent runs, `'auto'` switching, lost devices, `RUN_TABLE_MISSING` and `RUN_GPU_FAILED`.

## The browser demo

`examples/browser-demo` is a zero-dependency static page comparing CPU and WebGPU (`navigator.gpu`) on `examples/tag` and `examples/retrieve` over 20 fixed dev inputs each, never a test row. It outputs `window.result` JSON, Copy JSON and `?report` POST with adapter, `navigator.userAgent`, decoded results, max logit gap, timings and pass/fail.

First run on 22 November 2026:

| Model               | Browser and adapter                                     | Largest difference | Tolerance | Decoded results differ |
| ------------------- | ------------------------------------------------------- | -----------------: | --------: | ---------------------: |
| `examples/tag`      | Chrome 155 on a MacBook Air (Apple M1), `apple metal-3` |            1.91e-6 |      1e-3 |                0 of 20 |
| `examples/retrieve` | Chrome 155 on a MacBook Air (Apple M1), `apple metal-3` |            5.72e-6 |      1e-3 |                0 of 20 |

Three Chrome runs matched. CPU medians ran 6 to 14 times faster than WebGPU due to upload, dispatch and readback overhead. Safari 17.4.1 has no `navigator.gpu` and ran CPU only. Other GPUs, Firefox, Safari with WebGPU and `examples/pooled` have not run.

## Generated release files

`gpu-engine promote` renders three files via `renderModelCard`, `renderResults` (`gpu-engine/harness`) and `src/weights.ts`:

- **`MODEL_CARD.md`.** Date, commit, definition hash, Brotli size, parameter and MAC counts, seal level, test reads (`reads.jsonl`), dev and test tables, seed scores, gate lines, data hashes and parity status. With matching `parity.json`, it names the adapter (such as `software adapter (llvmpipe)`), `Real GPU:` (`not run` on software adapters) and `Real browser: not run`.
- **`RESULTS.md`.** Dev table, test table and gate lines.
- **`src/weights.ts`.** `weightsHex`, lowercase hex (`0-9a-f`) of `weights/<name>.bin`.

Never edit generated files by hand; `promote --verify` and `doctor` fail with `VERIFY_FILE_STALE` on any byte change.

## CI verification

```sh
gpu-engine promote --verify
```

`promote --verify` is the CI gate. It reads no test data and needs no level 3 key ([Evaluate and promote](/docs/build/evaluate-and-promote)).

## Building and ship checks

```sh
npm run build
gpu-engine doctor
```

`npm run build` runs [`gpu-engine build`](/docs/reference/cli#gpu-engine-build) to write `dist/index.mjs`, `dist/index.d.mts`, and `src/table.ts` for `retrieve`. See [Use a model in an app](/docs/build/use-in-an-app) to install it.

When `dist/` exists, `gpu-engine doctor` checks `package.json`, `npm pack --dry-run --json --ignore-scripts` and `weights/<name>.bin` without writing files:

| Check                                                                                                                                                                                                      | Code                    |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| `package.json` parses and `npm pack --dry-run --json` lists files                                                                                                                                          | `SHIP_PACKAGE_INVALID`  |
| No `dependencies`, `peerDependencies`, `optionalDependencies`, `bundleDependencies` or `bundledDependencies`; no packed script loads a module (`import`, `export ... from`, `import('x')`, `require('x')`) | `SHIP_DEPENDENCY_FOUND` |
| Packed file holds `weights/<name>.bin` as lowercase hex once promoted                                                                                                                                      | `SHIP_BUILD_STALE`      |
| Recorded `report.json` `table` keeps its SHA-256 and its rows are packed                                                                                                                                   | `SHIP_BUILD_STALE`      |
| Every packed file is `package.json` or in `eval.ship.files`                                                                                                                                                | `SHIP_FILE_NOT_ALLOWED` |
| Summed Brotli bytes (quality 11) excluding `package.json` `<= eval.ship.brotliBytes`                                                                                                                       | `SHIP_SIZE_EXCEEDED`    |

Without `eval.ship` or `dist/`, `doctor` prints a note. Scaffolded `.github/workflows/ci.yml` and CI `gate` run `npm run build`, `gpu-engine doctor` and `gpu-engine promote --verify` under `set -euo pipefail`.

See [Diagnostics](/docs/reference/diagnostics) for every `PARITY_*`, `VERIFY_*` and `SHIP_*` code.
