---
title: Run a model
description: Load binary weights on CPU or WebGPU with loadModel, handle [error, data] tuples, use retrieve tables and inspect the weights format.
navigation.order: 5
icon: i-lucide-cpu
---

`loadModel(weights, options)` loads a binary weights file for `tag`, `pooled` or `retrieve` models and never rejects. The file embeds its definition; pass `definition` to type output and check its hash.

```ts
import { readFile } from 'node:fs/promises'
import { loadModel } from 'gpu-engine'
import definition from './my-model.model.ts'

const model = await loadModel(await readFile('weights/my-model.bin'), { backend: 'auto', definition })
const [error, tags] = await model.run('call me tomorrow at 5pm')
if (error) console.log(error.code, error.fix)
else console.log(tags) // ('start' | 'inside' | 'none')[]
console.log(model.inspect()) // { backend, reason, bytes, macs, inputMax?, head? }
await model.destroy() // frees the GPU buffers and device; later runs return RUN_MODEL_DESTROYED
```

`weights` must be a `Uint8Array` or `ArrayBuffer`, else `WEIGHTS_FORMAT_INVALID`. If loading fails, `loadModel` still resolves: every `run` returns that error and `inspect().reason` names it.

| Option       | Required   | Meaning                                                                                                                                              |
| ------------ | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `backend`    | Yes        | `'auto'`, `'webgpu'` or `'cpu'`. No default (`RUN_BACKEND_UNAVAILABLE`)                                                                              |
| `definition` | No         | Types output from head labels and checks file hash (`WEIGHTS_DEFINITION_MISMATCH`, budgets excluded)                                                 |
| `gpu`        | No         | WebGPU entry point without `navigator.gpu` (`create([])` from `webgpu` in Node, kept referenced); typed `GpuEntryPoint` (`requestAdapter` only)      |
| `table`      | `retrieve` | Non-empty `{ id, text }[]` with unique non-empty `id` and string `text`; encoded once on CPU, uploaded after weights on WebGPU (`RUN_TABLE_MISSING`) |

`model.run(input)` takes a string or `{ text, flags }`, one boolean per token of `tokenize(text)` per declared flag, own keys only. Empty text runs on every head: `tag` returns `[]`, `pooled` decodes its bias and `retrieve` ranks rows against its bias. Tokens past `input.max` are ignored.

### Running a `retrieve` model

Pass `table` to `loadModel`. Inline or `as const` tables narrow `id` to a literal union, else `string`. `run` returns `RetrieveMatch<Id>[]`, highest score first, table order on ties.

```ts
import { readFile } from 'node:fs/promises'
import { loadModel } from 'gpu-engine'
import definition from './command-lookup.model.ts'

const table = [
  { id: 'open-file', text: 'open a file' },
  { id: 'save-file', text: 'save the current document' },
] as const

const model = await loadModel(await readFile('weights/command-lookup.bin'), { backend: 'auto', definition, table })
const [error, matches] = await model.run('save my work')
if (!error) console.log(matches[0]) // { id: 'open-file' | 'save-file', score: number }
```

## Non-throwing `[error, data]` results

`model.run(input)` resolves to `RunResult<Data>`: `[error, undefined]` or `[undefined, data]`. It never throws.

| Case                                                                          | Code                                                                                                                                                                         |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Load failure, on every `run`                                                  | `WEIGHTS_FORMAT_INVALID`, `WEIGHTS_VERSION_UNSUPPORTED`, `WEIGHTS_DEFINITION_MISMATCH`, `RUN_BACKEND_UNAVAILABLE`, `RUN_GPU_FAILED`, `RUN_HEAD_MISSING`, `RUN_TABLE_MISSING` |
| Bad input, unknown flag or wrong flag count (never quotes text)               | `RUN_INPUT_INVALID`                                                                                                                                                          |
| Non-finite logit or retrieve score                                            | `RUN_OUTPUT_NONFINITE`                                                                                                                                                       |
| GPU validation error or lost device (`'auto'` below threshold still uses CPU) | `RUN_GPU_FAILED`                                                                                                                                                             |
| Run after `destroy()`                                                         | `RUN_MODEL_DESTROYED`                                                                                                                                                        |
| Other backend error                                                           | `RUN_FAILED`                                                                                                                                                                 |

Every `RunError` is a `Diagnostic` (`{ code, message, why, fix, file?, line? }`) with a `RunCode` ([Diagnostics](/docs/reference/diagnostics)).

## Concurrent runs and `destroy`

Overlapping runs match sequential results; WebGPU queues them in call order on shared buffers. Each run picks its `'auto'` backend and updates `inspect()`.

`await model.destroy()` waits for running calls, frees GPU buffers and device, and never rejects. Later runs return `RUN_MODEL_DESTROYED`. On CPU it frees nothing and ends runs.

## Backend selection and `availability`

The runtime checks `options.gpu`, then `navigator.gpu`, touching no WebGPU globals on import. `'cpu'` always runs on CPU, `'webgpu'` requires WebGPU (`RUN_BACKEND_UNAVAILABLE` or `RUN_GPU_FAILED` if unavailable), and `'auto'` follows these rules in order:

1. No WebGPU entry point: CPU.
2. `macsPerToken * input.max < AUTO_WEBGPU_MIN_MACS`: CPU, no device opened.
3. No adapter (`no WebGPU adapter`) or startup error (`WebGPU failed to start`): CPU.
4. Opens WebGPU; picks CPU when `macsPerToken * tokens < AUTO_WEBGPU_MIN_MACS`, else WebGPU.

```ts
import { availability } from 'gpu-engine'
import definition from './my-model.model.ts'

console.log(await availability({ definition })) // { backend, reason }
```

`availability({ definition, gpu? })` checks rules 1, 2 and the adapter check of rule 3 without loading weights or opening a device, and never throws. Rule 2 returns `'cpu'` for every model trained so far. When it returns `'webgpu'`, `reason` names the token threshold. Invalid definitions return `'cpu'` with their code.

### Running on WebGPU in Node

Install `webgpu@^0.6.2` and, on Linux without a GPU, `mesa-vulkan-drivers` for lavapipe. Keep `gpu` referenced while alive:

```ts
import { readFile } from 'node:fs/promises'
import { loadModel } from 'gpu-engine'
import { create } from 'webgpu'
import definition from './my-model.model.ts'

const gpu = create([])
const model = await loadModel(await readFile('weights/my-model.bin'), { backend: 'webgpu', definition, gpu })
const [error, tags] = await model.run('call me tomorrow at 5pm')
console.log(error ?? tags, model.inspect().reason)
```

### The `auto` threshold

`AUTO_WEBGPU_MIN_MACS` in `src/runtime/auto.ts` is `51314688` (51,314,688 multiply-adds per run), measured by `scripts/bench-threshold.ts` (`docs/measurements/auto-threshold.json`) on a software adapter (llvmpipe) via Dawn on a shared 4-core VM. Real GPU: not run. Real browser: not run. See [Status](/docs/start/status#open-questions) for sweep numbers. In [the browser demo](/docs/build/parity-and-ship#the-browser-demo) on Apple M1 in Chrome 155, CPU ran 6 to 14 times faster than WebGPU. Treat this value as a placeholder and pass `'webgpu'` or `'cpu'` directly when you know which backend you want.

## Inspecting a loaded model

| Field      | Type                              | Meaning                                  |
| ---------- | --------------------------------- | ---------------------------------------- |
| `backend`  | `'webgpu' \| 'cpu'`               | Active backend                           |
| `reason`   | `string`                          | Rule, request or load error              |
| `bytes`    | `number`                          | Weights byte length                      |
| `macs`     | `number`                          | `plan.macsPerToken`                      |
| `inputMax` | `number`                          | Loaded `input.max`, absent on load error |
| `head`     | `'tag' \| 'pooled' \| 'retrieve'` | Loaded head kind, absent on load error   |

## How the WebGPU pipeline runs

Both backends share the CPU featurizer. At load, WebGPU uploads float32 weights and compiles pipelines once. Each run dispatches WGSL op templates in one command encoder across two `input.max * maxWidth` scratch buffers, then reads logits back to CPU. For `retrieve`, CPU encodes table rows once at load and WebGPU runs one score pass. CPU calls `forward(plan, weights, rows, n)` in `gpu-engine/harness`, the trainer's forward pass.

## The weights file

Little-endian format version 1 (`GPEW`) lets external trainers export directly. All padding, reserved fields and unused bits must be zero. `toWeightsFile`, `encode`, `decode` and `dequantize` live in `gpu-engine/harness`; `encode(decode(bytes))` is byte-identical.

| Offset | Bytes | Field                                                            |
| ------ | ----- | ---------------------------------------------------------------- |
| 0      | 4     | Magic `GPEW`                                                     |
| 4      | 2     | u16 version (`1`)                                                |
| 6      | 2     | u16 flags (`0`)                                                  |
| 8      | 4     | u32 hash lane 0                                                  |
| 12     | 4     | u32 hash lane 1                                                  |
| 16     | 4     | u32 `D`, JSON bytes                                              |
| 20     | 4     | u32 `T`, tensor count                                            |
| 24     | `D`   | Canonical JSON (UTF-8), 4-byte padded                            |
| next   |       | `T` tensor records and `T` payloads in plan order, 4-byte padded |

Records hold UTF-8 name (`<op index>.<kind>.<tensor>`), bit width (`6` with `quant`, `32` without), rank, dimensions, f32 scale (`1` for float32) and payload length `P`. Int6 packs `level + 32` (`1` to `63`, `0` invalid) LSB-first in 6 bits. Canonical JSON serializes `{ head, input, name, net, quant? }` with sorted keys and no whitespace, hashed with two 32-bit FNV-1a lanes (SPEC section 5).

| Code                          | Trigger                                                                                                                                                                |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `WEIGHTS_FORMAT_INVALID`      | Bad magic, nonzero flags/padding/reserved bytes, bad length, non-canonical JSON, invalid definition, bad bit width/payload, non-finite/negative scale or int6 code `0` |
| `WEIGHTS_VERSION_UNSUPPORTED` | Magic is `GPEW` and version is not `1`                                                                                                                                 |
| `WEIGHTS_DEFINITION_MISMATCH` | Hash mismatch with JSON or `options.definition`, or tensors disagree with `plan(definition)`                                                                           |
