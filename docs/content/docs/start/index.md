---
title: What is gpu-engine
description: Goal, requirements, package layout, browser and Node entry points, the four-stage model pipeline, non-goals, and why the API stays low-level for coding agents.
navigation.order: 1
icon: i-lucide-compass
---

> [!NOTE]
> gpu-engine is pre-release and not published on npm yet (`package.json` is marked `private: true`). All v1 milestones (M0 through M6) are done: the seven commands `new`, `loop` (with `--regenerate`), `promote` (with `--verify`, `--seal` and `--scan`), `parity`, `inspect`, `doctor` and `build`, ship checks, all four layers and all three heads (`tag`, `pooled`, `retrieve`) work on CPU and WebGPU. WebGPU tests, `parity` and the `auto` threshold ran on a software adapter (llvmpipe); one real GPU in a real browser (Chrome on an Apple M1) matched the CPU on the browser demo, and Safari 17.4 has no WebGPU. Later-version features in SPEC section 6 (provenance, blind second labels, warm start, distillation and sweeps) are not implemented yet. See [Status](/docs/start/status).

## Goal

gpu-engine is a framework for building, tuning, evaluating and shipping tiny local models.

- **Small weights.** Models range from a few kilobytes to around 1 MB and train from scratch in seconds to minutes.
- **Browser first.** The primary runtime targets WebGPU with hand-written WGSL shaders.
- **CPU fallback.** The same weights file runs on the CPU in Node, on servers and in browsers without WebGPU.
- **Zero runtime dependencies.** Shipped models carry no external runtime packages.

## Requirements

- Node 24 or later for the CLI and the harness (training, the dev loop, `promote`, `build`). The CLI loads model and eval files with Node's own type stripping, so they use erasable TypeScript only and `.ts` extensions in relative imports.
- A built model package is one ES2023 module with no imports. It runs in Node and in browsers with ES2023 (Chrome and Edge 110, Firefox 115, Safari 16 or later), in pages and in workers.
- The CPU is the v0.1 runtime. WebGPU is experimental: it runs where `navigator.gpu` exists, or in Node with the `webgpu` package, and `backend: 'auto'` picks the CPU for every model trained so far.

## Package layout and entry points

The package combines two parts:

| Part             | Covers                                                                                                                                                      |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model kit        | Shared featurizer, closed layer catalog, trainer with int6 QAT, binary weights format, CPU runtime and WGSL runtime                                         |
| Workflow harness | Commands and checks from definition to release: scaffolding, datasets, data locks, training loop, evaluation tables, sealed test set, parity and ship gates |

Those parts are exposed through two entry points:

| Entry                | Target          | Exports                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu-engine`         | Browser or Node | `defineModel`, `defineEval`, `defineDataset`, `features`, `layers`, `heads`, `int6`, `sealed`, `tokenize`, `loadModel`, `availability`, `GpuEngineError`, and the types a model file, an eval file and an app use                                                                                                                                                                                                                                                                                                                                           |
| `gpu-engine/harness` | Node only       | CLI command runners (`runNew`, `runLoop`, `runPromote`, `runParity`, `runInspect`, `runDoctor`, `runBuild`), `loadProject`, `train`, `plan`, `forward`, weights helpers (`encode`, `decode`, `dequantize`, `toWeightsFile`), report renderers (`renderModelCard`, `renderResults`), diagnostic helpers (`diagnostics`, `diagnostic`, `engineError`, `formatDiagnostic`, `GpuEngineError`), and every type, the harness types included (`ModelPlan`, `WeightsFile`, `Project`, `TriesRow`, `Report`, `ParityFile`, `TrainData`, `SealedDigest` and the rest) |

Nothing reachable from `gpu-engine` imports a `node:` module or another package. The `gpu-engine` binary runs the [CLI](/docs/reference/cli).

## The four-stage pipeline

Every model runs through four fixed stages:

```txt
featurize -> net (closed layer catalog) -> head -> decode
```

| Stage       | Implemented by                          | Output                                             |
| ----------- | --------------------------------------- | -------------------------------------------------- |
| `featurize` | gpu-engine, configured by `input`       | Feature row indices for each token                 |
| `net`       | gpu-engine, using the closed catalog    | Hidden vector per token                            |
| `head`      | gpu-engine, using one head kind         | Token labels, whole-input scores or table rankings |
| `decode`    | Your own plain TypeScript or JavaScript | Your application result                            |

gpu-engine stops at the head output. Turning tags, numbers or rankings into dates, filters, routes or structured objects always stays in your own `decode` function.

### Head kinds

| Kind       | Output                                                          | Version and status |
| ---------- | --------------------------------------------------------------- | ------------------ |
| `tag`      | One label per token                                             | v1. Implemented    |
| `pooled`   | One class label or a fixed array of numbers for the whole input | v1. Implemented    |
| `retrieve` | One `{ id, score }` ranking per row of a candidate table        | v1. Implemented    |

## Designed for coding agents

The primary user is a coding agent working under a developer's direction.

The API stays low-level on purpose. `net` is always an explicit list of layers, with no presets or hidden defaults. In exchange, the library gives the reader four things:

| Guarantee                                | What it means                                                                                                                                        |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Exact layer docs                         | Every op lists its formula, byte cost, multiply-add cost, strengths and limits in the [layer catalog](/docs/reference/layers).                       |
| Define-time errors with fixes            | Invalid shapes, missing labels or impossible budgets throw inside `defineModel`, and bad eval options inside `defineEval`, with a code, why and fix. |
| A shipped skill                          | Starting layouts, tuning advice and agent rules bundled in `skills/gpu-engine/SKILL.md` and copied by `gpu-engine new`.                              |
| Fast iteration with an honest test score | `loop` tunes on dev in under a minute, and `promote` measures the final score on a sealed test set.                                                  |

## Non-goals

- Not a general-purpose deep-learning framework.
- No automatic differentiation. Every layer ships a hand-written backward pass.
- No large or pretrained weights.
- No hosted service or remote inference.
- No graph-to-shader compiler. Each layer carries its own WGSL template.

For the prior art that shaped this design, see SPEC section 13.

## Where to go next

- Walk through the workflow in [Quick start](/docs/start/quick-start).
- Read the five rules in [Rules for agents](/docs/start/agents).
- Check implemented exports and milestones in [Status](/docs/start/status), or run two trained models in the [playground](/playground).

Source: SPEC sections 1 to 4, 11, 12 and 13.
