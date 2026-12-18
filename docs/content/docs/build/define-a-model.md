---
title: Define a model
description: Declare token features, explicit layers, heads, int6 quantization, and budgets in defineModel, and check costs with plan.
navigation.order: 1
icon: i-lucide-file-code
---

Each model package has one `<name>.model.ts` file that default-exports `defineModel(...)`. It has no host dependency: it validates the definition, throws `GpuEngineError` with a fix on errors, and returns its argument unchanged.

```ts [my-model.model.ts]
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'my-model',
  input: f.tokens({ max: 64, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed({ size: 20 }), l.conv({ taps: 3 }), l.biScan({ size: 20 }), l.dense({ size: 20, activation: 'relu' })],
  head: h.tag({ labels: ['start', 'inside', 'none'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
})
```

Build parts with `features`, `layers`, `heads`, or `int6`. Each takes one options object, adds no defaults, runs no checks, and returns plain JSON (`l.dense({ size: 20, activation: 'relu' })` is `{ kind: 'dense', size: 20, activation: 'relu' }`). `budgets` is a plain object. `name` names the package, files, and `weights/<name>.bin` and must match `^[a-z][a-z0-9-]{0,63}$` (`DEFINE_NAME_INVALID`).

## Configuration fields

### `input`

`f.tokens({ max, rows })` configures the shared CPU featurizer. `tokenize(text)` keeps up to `max` tokens and fills `rows`:

| Builder                  | Token feature                                                  | Slots | Rows      |
| ------------------------ | -------------------------------------------------------------- | ----- | --------- |
| `f.shape()`              | Character class (8) and code-point length bucket (5)           | 2     | 13        |
| `f.hash({ buckets, k })` | `k` distinct 32-bit FNV-1a hashed rows (lowercased, NFC UTF-8) | `k`   | `buckets` |
| `f.flag({ name })`       | Caller boolean per token (`-1` when false or omitted)          | 1     | 1         |

Hashing replaces a learned vocabulary. Trainer, CPU, and WebGPU share this CPU featurizer and get identical rows. `tokenize` walks Unicode code points (no split surrogate pairs) and returns `{ text, start, end }[]` with UTF-16 half-open offsets:

```ts
import { tokenize } from 'gpu-engine'

tokenize('tomorrow at 5pm').map((token) => token.text) // ['tomorrow', 'at', '5', 'pm']
```

Letters (`\p{L}`) join letters, digits (`\p{Nd}`) join digits, marks (`\p{M}`) attach to the previous token, whitespace (`\p{White_Space}`) splits tokens, and other code points stand alone (`don't` becomes `don`, `'`, `t`).

### `net`

`net` is an explicit list from the closed v1 catalog, with no presets. It starts with one `embed` and cannot repeat it.

| Builder                         | What it computes                                                             |
| ------------------------------- | ---------------------------------------------------------------------------- |
| `l.embed({ size })`             | Sums active feature rows plus bias                                           |
| `l.conv({ taps })`              | Depthwise 1D conv over odd `taps` neighbours with `tanh`                     |
| `l.biScan({ size })`            | Bidirectional gated affine scan (`2 * size` channels, forward then backward) |
| `l.dense({ size, activation })` | Per-token linear layer (`'relu'`, `'tanh'`, or `'none'`)                     |

See [Layer catalog](/docs/reference/layers) for formulas, initialisations, costs, and tradeoffs.

### `head`

| Kind       | Builder                                           | Output                                       |
| ---------- | ------------------------------------------------- | -------------------------------------------- |
| `tag`      | `h.tag({ labels })`                               | One label per token                          |
| `pooled`   | `h.pooled({ labels })` or `h.pooled({ outputs })` | One class label or `outputs` numbers         |
| `retrieve` | `h.retrieve({ size })`                            | `{ id, score }` per table row, highest first |

`labels` needs at least two distinct non-empty strings. `pooled` takes `labels` or positive integer `outputs`, never both (type error; `DEFINE_HEAD_LABELS` in JS).

`retrieve` runs the input and each `{ id, text }` table row through one shared tower (`net` plus the `pooled` op, `out = size` floats). The score step has no tensors: `score[r] = sum over i of query[i] * table[r, i]` (double sum, float32 output), costing `rows * size` multiply-adds per run outside `macsPerToken`. Ties keep table order.

```ts [command-lookup.model.ts]
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'command-lookup',
  input: f.tokens({ max: 12, rows: [f.hash({ buckets: 8192, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.dense({ size: 16, activation: 'tanh' })],
  head: h.retrieve({ size: 16 }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 30_000, macsPerToken: 1_000 },
})
```

### `quant`

`int6({ qatFrom })` turns on straight-through int6 QAT at step share `qatFrom` (`0` to `1`; `DEFINE_QUANT_INVALID` otherwise). Omit for float32 ([Quantization-aware training](/docs/build/train-and-tune#quantization-aware-training)).

### `budgets`

`brotliBytes` caps Brotli (quality 11) weights bytes; `macsPerToken` caps plan multiply-adds per token. Both must be positive integers (`DEFINE_BUDGET_INVALID`). `defineModel` checks `macsPerToken` exactly and rejects if non-embedding int6 bytes exceed `2 * budgets.brotliBytes`. Actual Brotli size is checked after training (`BUDGET_BYTES_EXCEEDED`).

## Define-time errors

`defineModel` runs `plan` and `checkBudgets`, throwing `GpuEngineError` with `{ code, message, why, fix }` ([Diagnostics](/docs/reference/diagnostics)):

| Code                     | Trigger                                                                          |
| ------------------------ | -------------------------------------------------------------------------------- |
| `DEFINE_NAME_INVALID`    | `name` fails `^[a-z][a-z0-9-]{0,63}$`                                            |
| `DEFINE_NET_ORDER`       | Empty `net`, no leading `embed`, or duplicate `embed`                            |
| `DEFINE_LAYER_SHAPE`     | Bad layer or `retrieve` size, bad `taps`, unknown activation or layer            |
| `DEFINE_HEAD_LABELS`     | Bad `labels` or `outputs`, wrong `pooled` or `tag` options, unknown head         |
| `DEFINE_FEATURE_ROW`     | Bad `max`, `buckets`, `k`, or flag, empty `rows`, duplicate `shape`, unknown row |
| `DEFINE_BUDGET_EXCEEDED` | Over `macsPerToken`, or non-embedding int6 bytes over `2 * budgets.brotliBytes`  |
| `DEFINE_QUANT_INVALID`   | `quant` is not `int6` with finite `qatFrom` in `0` to `1`                        |
| `DEFINE_BUDGET_INVALID`  | Non-positive or non-integer budget                                               |

```ts
import { GpuEngineError, defineModel, features as f, heads as h, layers as l } from 'gpu-engine'

try {
  defineModel({
    name: 'too-big',
    input: f.tokens({ max: 64, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
    net: [l.embed({ size: 64 }), l.biScan({ size: 64 })],
    head: h.tag({ labels: ['start', 'inside', 'none'] }),
    budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
  })
} catch (error) {
  if (error instanceof GpuEngineError) console.log(error.diagnostic.code, error.diagnostic.fix)
}
```

Formatted with `formatDiagnostic(error.diagnostic)`:

```txt
DEFINE_BUDGET_EXCEEDED: the layers need 17152 multiply-adds per token, budgets.macsPerToken is 3200
  why: The layers already exceed a budget before any training: multiply-adds per token, or a packed int6 size that cannot fit the Brotli budget.
  fix: Shrink a layer (embed size, scan size, dense size, hash buckets) or raise the budget in `budgets`.
```

Runtime inference never throws: `model.run(input)` returns `[error, data]` ([Non-throwing results](/docs/build/run-a-model#non-throwing-error-data-results)).

## Inspecting op costs with `plan`

`plan(definition)` (`gpu-engine/harness`) returns `ops` (`inWidth`, `outWidth`, `tensors`, `macs`), `size` (parameters), `macsPerToken`, `slots`, `rows`, `maxTokens`, `outWidth`, and 16-hex `hash`:

```ts
import { plan } from 'gpu-engine/harness'
import model from './my-model.model.ts'

const planned = plan(model)
console.log(planned.size, planned.macsPerToken) // 5483 2640
for (const op of planned.ops) console.log(op.spec.kind, op.inWidth, op.outWidth, op.macs)
```

| Op                                        | In  | Out | Multiply-adds        |
| ----------------------------------------- | --- | --- | -------------------- |
| `embed({ size: 20 })`                     | 4   | 20  | 80                   |
| `conv({ taps: 3 })`                       | 20  | 20  | 60                   |
| `biScan({ size: 20 })`                    | 20  | 40  | 1,640                |
| `dense({ size: 20, activation: 'relu' })` | 40  | 20  | 800                  |
| `tag` (3 labels)                          | 20  | 3   | 60                   |
| Total                                     |     |     | 2,640 (budget 3,200) |

## Types and `decode`

`defineModel` preserves literal labels (`const` type parameter). `ModelOutput<typeof model, Id>` types the head output:

| Head                 | `ModelOutput<typeof model, Id>`                                                                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `tag`                | `Labels[number][]`                                                                                                                 |
| `pooled` (`labels`)  | `Labels[number]`                                                                                                                   |
| `pooled` (`outputs`) | `number[]`                                                                                                                         |
| `retrieve`           | `RetrieveMatch<Id>[]` (`{ readonly id: Id; readonly score: number }`; `Id` narrows on inline or `as const` `table`, else `string`) |

```ts
import type { ModelOutput } from 'gpu-engine'
import type model from './my-model.model.ts'

// ('start' | 'inside' | 'none')[]
type Tags = ModelOutput<typeof model>
```

Renaming or removing a label breaks typechecking in `decode` and evals. Keep `decode` in plain code: pass it to `defineEval` and call it after `model.run(input)`.
