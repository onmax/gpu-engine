---
title: What is gpu-engine
description: Build, train, evaluate and ship tiny local text models in TypeScript on CPU or WebGPU with zero runtime dependencies.
navigation.order: 1
icon: i-lucide-compass
---

`gpu-engine` builds, tunes, evaluates and ships tiny local text models in TypeScript. Weights range from a few kilobytes to about 1 MB, train from scratch in seconds to minutes, and run on WebGPU or the CPU with zero runtime dependencies.

## Requirements

- **CLI and harness.** Node 24 or later. Model and eval files use erasable TypeScript and `.ts` relative imports.
- **Shipped models.** One ES2023 module with no imports, for Node, workers, Chrome and Edge 110, Firefox 115 and Safari 16 or later.
- **Backends.** CPU is the v0.1 runtime. WebGPU is experimental (`navigator.gpu`, or `webgpu` in Node). `backend: 'auto'` picks CPU for models trained so far.

## Entry points

| Entry                | Runs in       | Holds                                                                                   |
| -------------------- | ------------- | --------------------------------------------------------------------------------------- |
| `gpu-engine`         | Browser, Node | Builders, `tokenize`, `loadModel`, `availability`, `GpuEngineError`, no `node:` imports |
| `gpu-engine/harness` | Node          | CLI runners, `train`, `plan`, `forward`, weights, reports, diagnostics                  |

The `gpu-engine` binary runs the [CLI](/docs/reference/cli). See [Status](/docs/start/status) for every export.

## Pipeline

```txt
featurize -> net (closed layer catalog) -> head -> decode
```

`gpu-engine` runs `featurize`, `net` from the [layer catalog](/docs/reference/layers), and `head`. Your own `decode` code returns your app's type.

| Head       | Output                        | Status          |
| ---------- | ----------------------------- | --------------- |
| `tag`      | One label per token           | v1, implemented |
| `pooled`   | One class or fixed numbers    | v1, implemented |
| `retrieve` | `{ id, score }` table ranking | v1, implemented |

## Built for coding agents

The API is low-level on purpose. List every layer in `net` with no presets, paired with [layer costs](/docs/reference/layers), define-time [diagnostics](/docs/reference/diagnostics), and a [sealed test set](/docs/build/evaluate-and-promote).

Not a general deep-learning framework. Each layer ships a hand-written backward pass and WGSL template, with no autodiff, pretrained weights, hosted inference or shader compiler.

Next: [Quick start](/docs/start/quick-start), [Rules for agents](/docs/start/agents), [Status](/docs/start/status) or [playground](/playground).
