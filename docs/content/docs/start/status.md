---
title: Status
description: Implementation status of gpu-engine exports, milestones M0 to M6, measured WebGPU adapters, and open questions.
navigation.order: 4
icon: i-lucide-milestone
---

`gpu-engine` is on npm. The API can change between `0.0.x` releases.

All v1 milestones (`M0` to `M6`) are done, and CI requires `M1` to `M6` (`pnpm milestones --require M1,M2,M3,M4,M5,M6`). All seven CLI commands, four layers, three heads, level 3 sealing (`promote --seal`), commit scanning (`promote --scan`), and ship checks work today. Nothing in `src/` throws `not implemented:`.

Not implemented (SPEC section 6, no milestone assigned): written or teacher data with provenance, blind second labels, warm start, distillation, and sweeps inside size budgets.

## Adapters and WebGPU

| Check                                     | Adapter and result                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CI tests (`pnpm test:gpu`)                | Dawn (`webgpu` package) on a software adapter (llvmpipe) in Node on a shared 4-core VM. Per-op WGSL matches CPU within `1e-5`; whole `tag`, `pooled`, and `retrieve` models match within `1e-3`. Real GPU: not run. Real browser: not run.                                                                                                                                                                                 |
| Promoted examples (`gpu-engine parity`)   | `examples/tag` (unit conversion phrases), `examples/pooled` (note kind), and `examples/retrieve` (command lookup) are promoted at level 2 with parity on a software adapter (llvmpipe). Real GPU: not run. Real browser: not run. Level 3 needs a repository secret, so it stays off for in-repo examples.                                                                                                                 |
| `auto` threshold (`AUTO_WEBGPU_MIN_MACS`) | `51,314,688` multiply-adds per run (five-sweep median on a software adapter (llvmpipe) on a shared 4-core VM). Real GPU: not run. Real browser: not run. Placeholder for real devices.                                                                                                                                                                                                                                     |
| Browser demo (`examples/browser-demo`)    | One real GPU in a real browser, run by hand: Chrome 155 on a MacBook Air (Apple M1, Metal 3) ran `examples/tag` and `examples/retrieve` on CPU and WebGPU over 20 dev inputs each. Largest logit gap: `5.72e-6` (tolerance `1e-3`), `0` of `20` decoded results different per model. CPU ran 6 to 14 times faster per run. Safari 17.4.1 has no WebGPU ([The browser demo](/docs/build/parity-and-ship#the-browser-demo)). |

## Entry points

Every export below is implemented.

### `gpu-engine`

Browser and Node; zero `node:` imports; public types name no WebGPU or DOM type.

| Export                                               | What it does                                                                                                                                                                        |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `defineModel`, `features`, `layers`, `heads`, `int6` | Validates model definitions ([Define a model](/docs/build/define-a-model), [Layer catalog](/docs/reference/layers)).                                                                |
| `defineEval`, `defineDataset`, `sealed`              | `defineEval(model, definition)` types and checks the eval ([Evaluate and promote](/docs/build/evaluate-and-promote#the-eval-file), [Data and splits](/docs/build/data-and-splits)). |
| `tokenize`                                           | Unicode code-point tokenizer with UTF-16 half-open offsets.                                                                                                                         |
| `loadModel`, `availability`                          | Runs `tag`, `pooled`, and `retrieve` on CPU and WebGPU (`auto`, `table`, `inspect()`, `destroy()`) ([Run a model](/docs/build/run-a-model)).                                        |
| `GpuEngineError`, public types                       | Carries `error.diagnostic` (`code`, `message`, `why`, `fix`, `file?`, `line?`).                                                                                                     |

### `gpu-engine/harness`

Node only.

| Export                                                                                          | What it does                                                                                                                                                                                                                                 |
| ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `plan`, `forward`                                                                               | Computes ops, offsets, parameters, `macsPerToken`, and definition hash; runs forward passes.                                                                                                                                                 |
| `encode`, `decode`, `dequantize`, `toWeightsFile`                                               | Weights format v1 with byte-identical `encode(decode(bytes))` ([The weights file](/docs/build/run-a-model#the-weights-file)).                                                                                                                |
| `train`                                                                                         | Adam, warm-up, cosine decay, int6 QAT, multi-seed budgets, `retrieve` shared-tower (`data.table`, `options.negatives`), `TRAIN_DIVERGED`. No file I/O; proven on 3,519 to 131,888 parameters ([Train and tune](/docs/build/train-and-tune)). |
| `loadProject`, `renderModelCard`, `renderResults`                                               | Loads `*.model.ts`, `*.eval.ts`, and `eval.table`; renders `MODEL_CARD.md` and `RESULTS.md`.                                                                                                                                                 |
| `runNew`, `runLoop`, `runPromote`, `runParity`, `runInspect`, `runDoctor`, `runBuild`           | All seven CLI commands, `--version`, and flags ([CLI](/docs/reference/cli)).                                                                                                                                                                 |
| `diagnostics`, `diagnostic`, `engineError`, `formatDiagnostic`, `GpuEngineError`, harness types | Full diagnostic registry and harness types ([Diagnostics](/docs/reference/diagnostics)).                                                                                                                                                     |

## Playground

- Pages covering unimplemented later-version behaviour state so and link here.
- The [playground](/playground) never runs `promote` and never lists, opens, exports, or prints anything under `data/test/`. Its examples ship no `data/test/` files.
- It runs trained weights on CPU in the browser with `loadModel` (tags, top 3 retrieve rows, or pooled output; bad lines and stale weights show as issues). It does not run `defineModel` or `plan`, show cost tables or budgets, or train.

## Milestones

CI runs `pnpm milestones --require M1,M2,M3,M4,M5,M6`.

| Milestone | Scope                                                              | Done when                                                                                       | Status |
| --------- | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- | ------ |
| M0        | Repository skeleton, `SPEC.md`, `AGENTS.md`, public types          | CI passes on `main` (check, typecheck, doctor, test, validate)                                  | Done   |
| M1        | `tag` kit on CPU: featurizer, layers, trainer, QAT, weights format | `tag` trains, quantizes, saves, loads, and runs on CPU; layers pass gradient tests              | Done   |
| M2        | Harness: datasets, loop, gate, sealed test set, promote            | `loop` runs under a minute; tests prove only `promote` reads `data/test/`                       | Done   |
| M3        | WGSL runtime and parity                                            | `parity` passes in CI on Dawn over lavapipe for every layer and fixture                         | Done   |
| M4        | Scaffold, docs, shipped package                                    | `new` writes a package that checks, builds, packs, and runs in an app; tarball ships `llms.txt` | Done   |
| M5        | `pooled` head                                                      | A `pooled` example completes promote and parity                                                 | Done   |
| M6        | `retrieve` head                                                    | A `retrieve` example completes the pipeline (one harness covers it)                             | Done   |

## Open questions

- **Does one harness cover `retrieve`?** Yes. `train`, `evaluate`, and `loadModel` use `eval.table`, `train.negatives`, and `loadModel`'s `table` option; `examples/retrieve` completes `promote` and `parity`. Only `train` has a retrieve-specific path (one tower pass per candidate row).
- **How far does the TypeScript trainer scale?** Examples train 3,519 to 131,888 parameters (mostly embedding rows) in 2 to 49 seconds per promote, all seeds included. Larger models are untested.
- **Are per-layer WGSL templates fast enough, or are fused kernels needed?** Fast enough at these sizes: all examples pass `parity`, and on Apple M1 in Chrome CPU ran 6 to 14 times faster than WebGPU, as `auto` predicts. Larger models on real GPUs remain open.
- **What is the CPU-versus-GPU threshold per device class?** Measured on one device class only: on a software adapter (llvmpipe) on a shared 4-core VM (five-sweep median), WebGPU beat CPU in every cell only from `51,314,688` multiply-adds per run (largest measured). WebGPU won 6 cells below it (from `258,048` up) and 4 of 6 cells from `3,207,168` up (threshold included), while CPU won width 128 at 256 tokens (`13,074,432`, `23.9 ms` vs `26.9 ms`). Earlier single-sweep runs chose `51,314,688`, `12,828,672`, and `13,074,432`. Real GPU: not run. Real browser: not run. Real-device thresholds remain open.
- **Can real browser parity run in CI rather than only locally?** Open.
