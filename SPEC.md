# gpu-engine spec

This file is the source of truth. A behaviour change lands here first, then in a test, then in code. MUST, MUST NOT, SHOULD and MAY have their RFC 2119 meanings and mark real invariants only.

## 1. Goal

gpu-engine is a framework to build, tune, evaluate and ship tiny models that run locally.

- Tiny means a few kilobytes to about 1 MB of weights, trained from scratch in seconds to minutes.
- Browser first. The main runtime is WebGPU with hand-written WGSL.
- A CPU fallback runs the same weights in Node, on servers and in browsers without WebGPU.
- The shipped model has zero runtime dependencies.

One package holds two parts:

| Part             | What it gives you                                                                                                                      |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Model kit        | A featurizer, a closed layer catalog, a trainer with quantization, a weights format, a CPU and a WGSL runtime                          |
| Workflow harness | Commands and rules that take a model from definition to release: data, training, evaluation, a sealed test set, parity and ship checks |

## 2. Who this is for

The primary reader and user is a coding agent, with a developer directing it.

The API is deliberately low-level. The developer or agent chooses the layers, and `net` is always an explicit list. The library does not hide the model behind presets.

What the library owes its reader instead:

| It owes                           | What that means                                                                                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Precise layer docs                | Every layer states what it does, its cost in bytes and multiply-adds, when it helps and when it does not                                          |
| Definition-time errors with a fix | A layout that cannot work throws at define time and says how to fix it: a head that does not match the labels, a budget the layers already exceed |
| Starting layouts                  | A starting layout per task and tuning advice in `docs/layers.md`, with costs checked against `plan()`                                             |
| A fast loop with an honest score  | The layout is found by trying. `loop` scores on dev in under a minute, and the reported score comes from a sealed test set (section 7)            |

## 3. Non-goals

- Not a general deep-learning framework.
- No autodiff. Every layer has a hand-written backward pass.
- No large or pretrained models.
- No hosted service. Nothing runs on a server you do not own.
- No graph-to-shader compiler. Each layer has its own WGSL template.

## 4. The pipeline

```
featurize -> net (closed layer catalog) -> head -> decode
```

| Step      | Who writes it                                  | Output                    |
| --------- | ---------------------------------------------- | ------------------------- |
| featurize | gpu-engine, configured by the model definition | Feature rows per token    |
| net       | gpu-engine, from the layer catalog             | A hidden vector per token |
| head      | gpu-engine, one of the head kinds              | Tags or scores            |
| decode    | You, in plain code                             | Your typed result         |

The decode step turns tags or scores into a typed result. It is always the developer's own plain code. gpu-engine never owns it.

Head kinds:

| Kind       | Output                                                      | Version | Status      |
| ---------- | ----------------------------------------------------------- | ------- | ----------- |
| `tag`      | A label per token                                           | v1      | Implemented |
| `pooled`   | One output for the whole input: a class or a few numbers    | v1      | Implemented |
| `retrieve` | A score for the input against each row of a candidate table | v1      | Implemented |

Implemented means forward, backward, gradient test, CPU and WGSL, trained through the generic trainer and run through `loadModel` (section 5, Layer catalog).

## 5. Model kit

### Featurizer

One featurizer is shared by the trainer and the runtime. The same code produces the same rows in both places.

- A tokenizer splits text into tokens.
- Each token gets feature rows: FNV-style hashed rows of its spelling, a word shape row, and flags the caller supplies.
- There is no learned vocabulary. Hashing maps any token to a fixed number of rows.

The trainer and the runtime MUST produce identical feature rows for the same input. The WebGPU runtime receives the rows the CPU featurizer computed; there is no second featurizer.

#### Tokenizer

`tokenize(text)` returns `{ text, start, end }[]`. Offsets are UTF-16 code units, half-open, so `token.text === text.slice(start, end)`. Case is kept and the text is not normalised, so offsets always point into the caller's string. The tokenizer walks code points and never splits a surrogate pair. Each code point has one class:

| Class  | Unicode test      | Effect                                                                  |
| ------ | ----------------- | ----------------------------------------------------------------------- |
| letter | `\p{L}`           | Joins the letter run before it, else starts one                         |
| digit  | `\p{Nd}`          | Joins the digit run before it, else starts one                          |
| mark   | `\p{M}`           | Joins the token before it, whatever its class; else starts a letter run |
| space  | `\p{White_Space}` | Ends the current token and is never part of one                         |
| other  | anything else     | A token of its own (marks after it still join it)                       |

Consequences: `3km` is `3`, `km`; `don't` is `don`, `'`, `t`; `e-mail` is `e`, `-`, `mail`; a decomposed `é` stays one letter token; `❤️` (a symbol and a variation selector, which is a mark) is one token; a joiner (U+200D, class other) is its own token, so an emoji sequence joined by it is several tokens; `²` and `½` are `\p{N}` but not `\p{Nd}`, so each is a token of class other.

#### Feature rows

`features.tokens({ max, rows })` lists the feature rows of a model. Each row owns a block of consecutive embedding rows and a block of consecutive slots per token, in list order: a block starts where the block before it ends, the first at 0. `rowLayout(input)` returns `{ slots, rows, blocks }`: the slots per token, the embedding rows in total, and per row its first embedding row, embedding row count, first slot and slot count. A slot holds an absolute embedding row index (the block's first row plus a row inside the block) or `-1` when empty.

| Row                             | Slots | Embedding rows | Slot values                                                             |
| ------------------------------- | ----- | -------------- | ----------------------------------------------------------------------- |
| `features.shape()`              | 2     | 13             | Slot 0: the character class, rows 0 to 7. Slot 1: 8 + the length bucket |
| `features.hash({ buckets, k })` | `k`   | `buckets`      | Slot `j`: the `j`-th distinct hashed row of the token                   |
| `features.flag({ name })`       | 1     | 1              | Row 0 when the caller's flag is on for the token, else `-1`             |

Character class of a token, slot 0 of a shape row:

| Row | Class       | Rule                                                                                 |
| --- | ----------- | ------------------------------------------------------------------------------------ |
| 0   | lower       | A letter token whose cased letters are all lowercase                                 |
| 1   | upper       | A letter token whose cased letters are all uppercase, including one uppercase letter |
| 2   | title       | A letter token whose first cased letter is uppercase and every other one lowercase   |
| 3   | mixed       | Any other letter token with cased letters                                            |
| 4   | caseless    | A letter token without cased letters, such as CJK or Arabic script                   |
| 5   | digits      | A digit token                                                                        |
| 6   | punctuation | An other token whose first code point is `\p{P}`                                     |
| 7   | other       | Any other token: symbols, emoji, controls                                            |

Uppercase letters are `\p{Lu}` and `\p{Lt}`, lowercase letters are `\p{Ll}`; marks and uncased letters (`\p{Lm}`, `\p{Lo}`) do not count. Rules are applied from row 0 down; a token with one uppercase letter is upper, not title.

Length bucket, slot 1 of a shape row, by code points of the token text: 1 is bucket 0, 2 is 1, 3 to 4 is 2, 5 to 7 is 3, 8 or more is 4.

Hashed rows. The key is the token text lowercased (`toLowerCase`, locale-independent), then normalised to NFC, then encoded as UTF-8. Slot `j` (0 to `k - 1`) hashes the key with 32-bit FNV-1a, `h = basis_j`, then for each byte `h = (h XOR byte) * 16777619 mod 2^32`, with `basis_j = (2166136261 + j * 2654435769) mod 2^32` (`basis_0` is the standard FNV offset basis). Its row inside the block is `h mod buckets`; while an earlier slot of the same token holds that row, the row moves to `(row + 1) mod buckets`. The `k` rows of one token are therefore distinct. The same two-lane hash, lanes `basis_0` and `basis_1` over raw bytes, written as 16 lowercase hex characters, lane 0 first, is `hashBytes`, the definition hash of the weights file.

Flags. A model input is `string | { text, flags? }`. `flags` maps a declared flag name to one boolean per token of `tokenize(text)`, counted before truncation. All own string keys count, including non-enumerable ones, so a flag named `constructor` or `toString` is never read from the prototype. A flag the definition declares but the input leaves out is off for every token; a string input has every flag off. `featurize` throws `RUN_INPUT_INVALID` (the runtime returns it as the run's error) when the input is not a string or a `{ text }` object, when `flags` names a flag the definition does not declare, or when a flag list is not an array of booleans with one entry per token. The message names the flag and the counts, never the text.

Truncation. `featurize(input, value)` returns `{ count, slots, rows }` with `count = min(token count, max)` and `rows` an `Int32Array` of `count * slots`, where `rows[t * slots + s]` is slot `s` of token `t`. Tokens after the first `max` get no rows and no output. Empty text gives `count = 0`.

Definition checks. `rowLayout` throws `DEFINE_FEATURE_ROW` when the input is not an object of kind `tokens`, `max` is not a positive integer, `rows` is empty, a row has an unknown kind, `buckets` is not a positive integer, `k` is not an integer from 1 to `buckets`, a flag name is empty, there is more than one shape row, or two flag rows share a name. The builders return plain objects; the check runs wherever a layout is built, which includes `defineModel`. Their types keep what the arguments say: `features.flag(name)` keeps `name` as a literal type and `features.tokens` keeps its list of rows, so `defineEval` can tell whether a model declares flag rows (section 11).

#### Seeded random numbers

`createRandom(seed)` is mulberry32: the state starts at `seed` as an unsigned 32-bit integer, and each call adds `0x6d2b79f5` to it and mixes it into a number in [0, 1) with a resolution of 2^-32. The same seed gives the same sequence on every platform. Dataset generators and weight initialisation take it as `random`.

### Layer catalog

The catalog is closed. v1 has four layers:

| Layer    | What it does                                                                                                |
| -------- | ----------------------------------------------------------------------------------------------------------- |
| `embed`  | Sums the embedding rows of a token's features into one vector                                               |
| `conv`   | Mixes each token with its neighbours over a fixed number of taps                                            |
| `biScan` | A bidirectional gated affine scan: `state[t] = gate[t] * state[t-1] + candidate[t]`, run in both directions |
| `dense`  | A fully connected layer with an activation                                                                  |

`biScan({ size })` in full, per direction and channel: `gate[t] = sigmoid(Wg x[t] + bg)`, `candidate[t] = (1 - gate[t]) * tanh(Wc x[t] + bc)`, `state[t] = gate[t] * state[t-1] + candidate[t]` with `state` starting at 0 before the first token. The forward direction runs `t = 0` to `n - 1`, the backward direction `t = n - 1` to `0`. The candidate term carries the factor `(1 - gate)`, so each state is a convex mix of the previous state and `tanh(...)` and stays in (-1, 1) for any length: a gate near 1 keeps the memory, a gate near 0 replaces it. Gate biases start spread evenly from 0 to 3 across the channels (every channel 0 when `size` is 1), so some channels keep a token for about one step and others for about twenty; candidate biases start at 0.

On WGSL the scan is two passes. The first computes every gate and every `tanh(...)`, one invocation per token and output channel, since neither depends on another token. The second divides each channel into up to 32 contiguous chunks. Each chunk checks up to 128 preceding steps. It starts at zero if that reaches the beginning of the scan, or from opposite bounds otherwise. If the results differ at any boundary, that channel runs in order from the start. The two arrays need `2 * out` floats per token, while `output` and `temp` are each only sure to hold `out`, so the gates go to `output`, where the second pass replaces each with its state, and the `tanh(...)` values to `temp`.

The `tag` head is a linear step to one logit per label for every token. Decode is the argmax per token (the first label on a tie); softmax stays on the CPU and is used only by the training loss, softmax cross-entropy per token averaged over the `n` tokens. Its gold is one head label per token of the tokenized text, counted before truncation: a label count other than the token count is `DATA_ROW_INVALID`, a label outside the head is `DATA_LABEL_UNKNOWN`, and labels for tokens cut at `input.max` are checked the same way, then dropped with their tokens.

The `pooled` head pools, then takes one linear step for the whole input. Over the `n` tokens of its input `x [n, in]`, `pooled[i]` is the mean of `x[t, i]` over the tokens and `pooled[in + i]` its max (both 0 when `n` is 0, so an empty input gives the bias), then `logits[o] = bias[o] + sum over j of weight[o, j] * pooled[j]`. The forward pass returns `out` values, not `n * out`. In the backward pass the mean half spreads its gradient evenly, `1 / n` to every token, and the max half sends its whole gradient to the token that holds the max; on a tie that is the first such token and no other. Its two forms differ only in loss, gold and decode:

- Class (`labels`): softmax cross-entropy over the labels. Gold is one head label, else `DATA_ROW_INVALID`; a label outside the head is `DATA_LABEL_UNKNOWN`. Decode is the argmax label (the first label on a tie).
- Values (`outputs`): mean squared error averaged over the outputs. Gold is an array of `outputs` finite numbers, else `DATA_ROW_INVALID`. The loss reads each gold number as given, a double, never its float32 rounding, so a gold of 16777217 against a logit of 16777216 costs 1. Decode returns the logits as numbers.

On WGSL the pool is one unified 2D pass with `@workgroup_size(8, 32)` (8 contiguous channels by 32 lanes per channel per workgroup, dispatched across x and y when channels exceed one row and z per run), writing `2 * in` floats to `temp`, and the linear step a second pass, one invocation per output. A model whose `temp` holds fewer than `2 * in` floats has `maxTokens` 1, where mean and max both equal the one token, so it runs a single linear pass that reads the input directly.

The pooled and retrieve heads MUST return a finite channel mean for finite token values. On WGSL each lane processes every 32nd token and records the sum of safe values, the maximum and an overflow flag (`abs(v) > 2^120 / n`), then reduces the 32 lanes in workgroup memory. When no token exceeds the threshold it writes the unscaled mean, without scaling small inputs down first. When any magnitude could overflow a float32 sum, it rescans the channel in order scaled down by a common power of two (`ldexp`), clamps the scaled mean to the channel's scaled minimum and maximum, then restores the scale. Equal values on this path give that value exactly. Opposite values that cancel before a smaller token preserve its contribution within float32 precision. CPU accumulation uses doubles. The linear projection after pooling still uses float32 on WebGPU and can overflow independently.

The `retrieve` head scores an input against the rows of a table through one shared tower. The tower is the `net` and the head's op, which is the `pooled` pool and linear step with `out = size`, so any text becomes a vector of `size` floats. A table is a list of `{ id, text }` rows; each row's text goes through the same tower, giving the row vectors `table [rows, size]`. The score step is an op of its own, with no tensors: `score[r] = sum over i of query[i] * table[r, i]`, accumulated in doubles and stored as float32. Its backward pass sends `dQuery[i] = sum over r of dScore[r] * table[r, i]` to the input's tower and `dTable[r, i] = dScore[r] * query[i]` to each row's tower, so the gradient flows through both sides of the one tower.

- Gold is the array of the ids of the rows that answer the input: at least one, no id twice. Anything else is `DATA_ROW_INVALID`; an id that names no table row is `DATA_LABEL_UNKNOWN`. Train and dev ids are checked against the table in the data step, test ids when `promote` reads the test set.
- Training. The candidates of an example are its gold rows, then `train.negatives` other rows drawn without replacement from the seed's stream (every other row when the table has no more). The loss is softmax cross-entropy over the candidates' scores with every gold row counted as right: `loss = log sum over candidates of exp(score) - log sum over gold of exp(score)`. The input and each candidate run the forward pass with caches, and the backward walk runs once for the input and once per candidate. The default dev score is minus the mean of the same loss with the whole table as candidates.
- Decode ranks the rows: one `{ id, score }` per table row, the highest score first, table order on a tie. `-0` and `0` tie. A run with a `limit` returns only the start of that ranking (section 9).
- On WGSL the tower runs the `pooled` passes, then the score step is one pass, one invocation per table row, reading the input's vector from the tower's output and the row vectors from the weights buffer, where they follow the model's parameters.

Every layer MUST ship, in one change:

1. a forward pass,
2. a hand-written backward pass,
3. a finite-difference gradient test,
4. a CPU implementation,
5. a WGSL template.

The contract these five parts follow (data layout, what the backward pass may write, the fixed WGSL bindings) is written in `docs/layers.md`, with each layer's cost and use.

`embed({ size })` computes `out[t] = bias + sum of table[r]` over the token's slots `r`: an empty slot (`-1`) adds nothing, and a row that appears in several slots adds once per slot. The table starts at zero, so a row that no training token reaches, such as an unseen hash bucket, adds nothing at run time. The bias starts uniform in [-0.1, 0.1): with the bias at zero too, every activation after `embed` starts at zero, a `relu` there passes no gradient, and the model cannot learn. `conv({ taps })` is depthwise, one kernel per channel: `out[t, i] = tanh(bias[i] + sum over j of kernel[j, i] * x[t + j - (taps - 1) / 2, i])`, where tokens before the first and after the last read as zero. Its centre tap starts at 1.

### Plan

`plan(definition)` (in `gpu-engine/harness`) turns a definition into the ordered ops (the `net` layers, then the head), each with its input width, output width, tensors and multiply-adds per token, plus the totals: `size` (parameters), `macsPerToken`, `slots`, `rows`, `maxTokens`, `outWidth` and the definition `hash`. All parameters live in one `Float32Array` of `size` values; each tensor is a `{ name, shape, offset, length }` slice of it, placed contiguously in the order of the table below, op after op. The plan owns this table, not the ops, so `defineModel` checks budgets before any layer runs.

`forward(plan, weights, rows, n)` walks the ops over `n` tokens of feature rows and returns the logits: `n * outWidth` values for a `tag` head, `outWidth` for a `pooled` or `retrieve` head. It is the only forward pass: the trainer and the CPU runtime both call it.

#### Tensors

A tensor's name in the plan and in the weights file is `<op index>.<kind>.<tensor>`, for example `0.embed.table` or `2.biScan.forward.gateWeight`. A matrix `[out, in]` is row-major: element `(o, i)` is at `offset + o * in + i`, and a linear step computes `y[o] = bias[o] + sum over i of weight[o, i] * x[i]`. `in` is the op's input width: `slots` for `embed`, the previous op's output width otherwise.

| Op                 | Tensors, in order                                                                                                                                                   | Output width                       | Multiply-adds per token    |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | -------------------------- |
| `embed({ size })`  | `table [rows, size]`, `bias [size]`                                                                                                                                 | `size`                             | `slots * size`             |
| `conv({ taps })`   | `kernel [taps, in]` (tap `j` reads token `t + j - (taps - 1) / 2`), `bias [in]`                                                                                     | `in`                               | `taps * in`                |
| `biScan({ size })` | `forward.gateWeight [size, in]`, `forward.gateBias [size]`, `forward.candidateWeight [size, in]`, `forward.candidateBias [size]`, then the same four for `backward` | `2 * size`, forward channels first | `4 * size * in + 2 * size` |
| `dense({ size })`  | `weight [size, in]`, `bias [size]`                                                                                                                                  | `size`                             | `size * in`                |
| `tag` head         | `weight [labels, in]`, `bias [labels]`                                                                                                                              | `labels`                           | `in * labels`              |
| `pooled` head      | `weight [out, 2 * in]`, `bias [out]`, after mean then max pooling over tokens; `out` is the label count or `outputs`                                                | `out`                              | `2 * in + 2 * in * out`    |
| `retrieve` head    | As `pooled`, with `out = size`                                                                                                                                      | `size`                             | `2 * in + 2 * in * size`   |

`rows` and `slots` come from the feature rows (Featurizer above). The linear step of a `pooled` or `retrieve` head runs once per input; it is counted in full per token, an upper bound. The `retrieve` score step has no tensors and costs `rows * size` multiply-adds per run for a table of `rows` rows, which `macsPerToken` does not count.

#### Definition-time checks

`defineModel` plans the definition and throws, each with a fix from `src/errors.ts`:

| Code                     | When                                                                                                                                                                                                                             |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DEFINE_NAME_INVALID`    | `name` is not a lowercase name of letters, digits and `-` that starts with a letter, at most 64 characters (`^[a-z][a-z0-9-]{0,63}$`, the rule `gpu-engine new` applies), so `weights/<name>.bin` always stays inside `weights/` |
| `DEFINE_NET_ORDER`       | `net` is empty, does not start with `embed`, or has a second `embed`                                                                                                                                                             |
| `DEFINE_LAYER_SHAPE`     | A size is not a positive integer, `taps` is not an odd positive integer, an activation is not `relu`, `tanh` or `none`, or a layer kind is outside the catalog                                                                   |
| `DEFINE_HEAD_LABELS`     | Fewer than two labels, an empty or repeated label, both or neither of `labels` and `outputs` on a `pooled` head, `outputs` on a `tag` head, or an unknown head kind                                                              |
| `DEFINE_FEATURE_ROW`     | The feature rows cannot be laid out (Featurizer above)                                                                                                                                                                           |
| `DEFINE_BUDGET_EXCEEDED` | `macsPerToken` is above `budgets.macsPerToken`, or the packed int6 bytes of every tensor except the embedding table are above twice `budgets.brotliBytes`                                                                        |
| `DEFINE_QUANT_INVALID`   | `quant` is present and is not `{ kind: 'int6', qatFrom }` with `qatFrom` a finite number from 0 to 1                                                                                                                             |
| `DEFINE_BUDGET_INVALID`  | `budgets.brotliBytes` or `budgets.macsPerToken` is not a positive integer, so no comparison against it means anything                                                                                                            |

The plan runs these checks, so the weights reader applies them to the definition a file carries too: a file whose definition breaks one, its name included, is `WEIGHTS_FORMAT_INVALID`.

The multiply-add check is exact. The byte check is a floor, so it never rejects a model that could fit. Measured with Brotli at quality 11 on packed int6 tensors (`test/kit/quant.test.ts`): Gaussian weights shrink to 0.97 of their packed size, Laplace weights to 0.87 and Student t weights (3 degrees of freedom) to 0.57, so no trained tensor reaches half. The embedding table is left out because hashed rows that no token reaches stay zero: a table with two thirds of its rows zero shrinks to 0.39. The real Brotli size is checked after training (`BUDGET_BYTES_EXCEEDED`).

### Quantization

- int6 quantization-aware training (QAT), switched on for the last part of the run (`qatFrom`).
- One symmetric scale per tensor: `scale = min(float32(max |w| / 31), MAX_SCALE)` over the tensor, `level = clamp(round(w / scale), -31, 31)` (`round` is JavaScript `Math.round`, halves toward positive infinity), and the weight becomes `float32(level * scale)`. A tensor of zeros has scale 0 and every level 0.
- `MAX_SCALE` is `1.0976848951050486e37` (float32 bits `0x7d042107`), the largest float32 whose `float32(31 * scale)` is finite. Only a tensor containing the largest float32 magnitude needs its computed scale lowered. Those extremes quantize to `+31` or `-31` and decode to the next smaller float32 magnitude. Other inputs can produce the capped scale directly.
- `quantizeInto(plan, source, target)` applies this tensor by tensor. QAT (straight-through) and the weights writer both use it, so the quantized weights the trainer scores are bitwise the weights the runtime decodes.
- The quantized model is the one that gets scored. Float scores are never reported as the model's score.

### Trainer

`train(definition, { train, dev, table? }, options, score?)` (in `gpu-engine/harness`) trains in TypeScript with the hand-written backward passes. It reads and writes no files: checkpoints come back as weights, and the harness writes them. A `retrieve` head needs `table`, its `{ id, text }` rows (`RUN_TABLE_MISSING` without), and `options.negatives`, a positive integer; other heads ignore both.

- Each example is featurized once. A step runs the one forward pass (`forward`, the CPU runtime's code) with caches, the head's `loss`, then each op's `backward` from the head back to `embed`. The trainer knows no head: a head supplies `encodeGold` and `loss`. The batch gradient is the mean of the examples' gradients. A `retrieve` head is the one exception: its loss needs a tower pass per candidate row, so the trainer runs the walk above for the input and for each candidate, joined by the score step (Layer catalog above). Table rows are featurized once.
- Optimizer: Adam (beta1 0.9, beta2 0.999, epsilon 1e-8, bias-corrected). The first moment estimate is float32, since it never exceeds the largest gradient. The second moment estimate is rounded to float32 too, but kept in float64 when float32 cannot hold it: the square of a gradient past about 1.8e19 is past the float32 range, and an estimate that became infinite would stop that weight for the rest of the run. Learning rate at step `k` of `total = epochs * ceil(train / batch)` planned steps, with `W = round(warmup * total)`: `learningRate * k / W` for `k <= W`, then `learningRate * (1 + cos(pi * (k - W) / (total - W))) / 2`, which reaches 0 at the last step. A run of one planned step has nothing to decay: its step uses `learningRate`. Since `warmup` is below 1, `W` is at most `total`.
- Unreached embedding rows: a row of the `embed` table that no train example and, for a `retrieve` head, no table row reaches starts at zero and never gets a gradient, so its weight and both moment estimates stay zero for the whole run, and a zero never sets the scale of its tensor. A step MAY therefore skip such rows, and the trainer does; the result MUST be bit for bit the one of a step that visits every weight. The trainer checks what the skip rests on: a row that holds a nonzero weight after a seed's `init` is never skipped, and before a checkpoint is scored every skipped weight, float and quantized, and its gradient must still be zero, else `train` throws.
- QAT, straight-through: from step `round(qatFrom * total)` on (counting from 0), forward and backward run on `quantizeInto` of the float weights and the step updates the float weights.
- Seeds run one after another. Seed `s` initialises every op from `createRandom(s)` in plan order and shuffles the train set from the same stream at each epoch start (a `retrieve` head also draws its negatives from it), so one seed gives the same weights, bit for bit, whenever the budget does not stop it.
- Budget: each seed gets an equal share of the time `budgetSeconds` has left when it starts. A seed that runs past its share stops after the current step, with `stoppedBy: 'budget'`.
- Dev scoring: at each epoch end, and once more for the final weights when the budget stops a run between epoch ends, the weights are quantized (when the definition has `quant`) and passed to `score`; higher is better. The default `score` is minus the mean dev loss. A seed's `best` checkpoint has the highest score it reached (the earliest on a tie) and its `last` checkpoint is its final weights, or after a divergence its last checkpoint with finite weights, so `best` is never worse than `last`. The result is the best checkpoint of the seed with the highest best score (the first seed on a tie), with every seed's score in `devBySeed` and every run's `best` and `last` in `runs`.
- Float scores are never reported: `score` only ever sees quantized weights when the definition has `quant`, and the returned weights are those quantized weights.
- Divergence: a seed whose summed batch loss is not finite at some step records that step as `divergedAt` in its run (the first such step, counting from 0), so the result reports it; a step after which a weight is not finite counts too, and the seed stops there, since such weights never recover. A checkpoint whose weights are not all finite is not scored or kept, so every checkpoint in a run, `last` included, can be written to a weights file. The default scorer gives a dev loss that is not finite a score of minus infinity, so such a checkpoint is never a seed's `best` while the seed has another. When a seed ends with no kept checkpoint above minus infinity, `train` throws `TRAIN_DIVERGED` naming the seed and the step.
- The options are checked as `defineEval` checks `train` (section 11), with the same code, `DEFINE_TRAIN_INVALID`; an empty train or dev set is `DATA_SET_TOO_SMALL`.

### Weights format

A documented binary format with a header, so an external trainer (for example PyTorch) can export into it. The file carries the canonical definition, so `loadModel(weights)` needs nothing else, and an exporter writes the definition JSON and the tensors of the table above. With `quant` every tensor is int6; without it every tensor is float32.

`encode(file)` writes it and `decode(bytes)` reads it; `encode(decode(bytes))` is byte-identical, because the reader rejects anything the writer would not write.

A stored int6 scale may exceed the cap used to generate new tensors. The reader reports `WEIGHTS_FORMAT_INVALID` if an actual stored level multiplied by the scale rounds to a non-finite float32. The writer throws `RangeError` for the same invalid combination. Regenerate an older file if it pairs scale `0x7d042108` with level `+31` or `-31`.

#### Byte layout

Format version 1. Little-endian. Every padding byte, reserved field and unused bit is zero. Offsets are from the start of the file.

| Offset | Bytes | Field                                                                         |
| ------ | ----- | ----------------------------------------------------------------------------- |
| 0      | 4     | Magic, the ASCII bytes `GPEW`                                                 |
| 4      | 2     | u16 format version, `1`                                                       |
| 6      | 2     | u16 flags, `0`                                                                |
| 8      | 4     | u32 definition hash, lane 0                                                   |
| 12     | 4     | u32 definition hash, lane 1                                                   |
| 16     | 4     | u32 `D`, the byte length of the definition JSON                               |
| 20     | 4     | u32 `T`, the tensor count                                                     |
| 24     | `D`   | The canonical definition JSON in UTF-8, then zero bytes up to a multiple of 4 |
| then   |       | `T` tensor records, in plan order                                             |
| then   |       | `T` payloads, in the same order                                               |

A tensor record:

| Bytes   | Field                                                                                      |
| ------- | ------------------------------------------------------------------------------------------ |
| 2       | u16 `L`, the byte length of the name                                                       |
| `L`     | The tensor name in UTF-8, then zero bytes up to a multiple of 4 from the start of the file |
| 1       | u8 bit width, `6` or `32`                                                                  |
| 1       | u8 rank `R`                                                                                |
| 2       | u16 reserved, `0`                                                                          |
| `4 * R` | u32 dimensions, outermost first                                                            |
| 4       | f32 scale: the int6 scale; `1` for float32 tensors                                         |
| 4       | u32 payload bytes `P`: `ceil(6 * count / 8)` for bit width 6, `4 * count` for 32           |

A payload is `P` bytes, then zero bytes up to a multiple of 4. A float32 payload holds the values as little-endian f32 in row-major order. An int6 payload holds each value as the code `level + 32` (1 to 63) in 6 bits, packed LSB first: value `k` occupies bits `6k` to `6k + 5` of the payload, where bit `b` is bit `b mod 8` of byte `floor(b / 8)`, and bit 0 of the code comes first. Code 0 is invalid. The weight is `float32(level * scale)`.

Canonical definition JSON: the object `{ head, input, name, net, quant }` (`quant` only when the definition has one; budgets are not part of it), keys sorted by code unit at every level, no whitespace, as `JSON.stringify` writes it. The definition hash is two FNV-1a 32-bit lanes over its UTF-8 bytes (no padding): lane `j` starts at `basis_j = (2166136261 + j * 2654435769) mod 2^32` (lane 0 `0x811c9dc5`, lane 1 `0x1f54177e`), then for each byte `h = (h XOR byte) * 16777619 mod 2^32`. As text it is the 16 lowercase hex characters of lane 0 then lane 1.

The reader fails with:

| Code                          | When                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `WEIGHTS_FORMAT_INVALID`      | Wrong magic, a nonzero flag, padding or reserved byte, a length past the end or trailing bytes, invalid UTF-8 or JSON, JSON not in canonical form, a definition that fails a definition-time check other than the budget, a bit width other than 6 or 32, a payload size that does not match the shape, a non-finite or negative scale or float, a scale of `-0`, an int6 level that dequantizes to infinity, a float32 tensor whose scale is not `1`, or int6 code 0 |
| `WEIGHTS_VERSION_UNSUPPORTED` | The magic matches and the version is not 1                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `WEIGHTS_DEFINITION_MISMATCH` | The stored hash is not the hash of the stored JSON, or the tensor count, a name, a shape or a bit width differs from `plan(definition)`                                                                                                                                                                                                                                                                                                                               |

The TypeScript trainer is only proven on models of up to about 130,000 parameters, most of them embedding rows (section 14). Larger models SHOULD be trained elsewhere and exported into the weights format.

## 6. Workflow harness

| Stage               | Feature                                                                   | Version | Proven by                                                                                          |
| ------------------- | ------------------------------------------------------------------------- | ------- | -------------------------------------------------------------------------------------------------- |
| Define              | `defineModel` with a typed config                                         | v1      | `test/kit/define.test.ts`, `test/index.test.ts`                                                    |
| Define              | Budgets for Brotli bytes and multiply-adds                                | v1      | `test/kit/define.test.ts`, `test/harness/gate.test.ts`                                             |
| Data                | `defineDataset` with seeded generators                                    | v1      | `test/harness/dataset.test.ts`                                                                     |
| Data                | Splits by group, such as schema, domain or meaning                        | v1      | `test/harness/dataset.test.ts`                                                                     |
| Data                | Data hashes                                                               | v1      | `test/harness/dataset.test.ts`, `test/harness/gate.test.ts`                                        |
| Data                | A check that splits share no vocabulary                                   | v1      | `test/harness/dataset.test.ts`                                                                     |
| Data                | Written or teacher data with provenance                                   | later   |                                                                                                    |
| Data                | Blind second labels                                                       | later   |                                                                                                    |
| Train               | Adam, warm-up and cosine decay                                            | v1      | `test/train/adam.test.ts`                                                                          |
| Train               | QAT                                                                       | v1      | `test/train/trainer.test.ts`, `test/kit/quant.test.ts`                                             |
| Train               | Best and last checkpoints                                                 | v1      | `test/train/trainer.test.ts`                                                                       |
| Train               | A wall-clock budget                                                       | v1      | `test/train/trainer.test.ts`                                                                       |
| Train               | Multi-seed runs                                                           | v1      | `test/train/trainer.test.ts`                                                                       |
| Train               | Warm start and distillation                                               | later   |                                                                                                    |
| Evaluate            | Baselines and an oracle in the same table as the model                    | v1      | `test/harness/evaluate.test.ts`, `test/harness/report.test.ts`                                     |
| Evaluate            | Per-set floors against the last promoted model                            | v1      | `test/harness/gate.test.ts`, `test/harness/promote.test.ts`                                        |
| Evaluate            | A noise-tolerant gate                                                     | v1      | `test/harness/gate.test.ts`                                                                        |
| Sealed test set     | Only `promote` reads it (section 8)                                       | v1      | `test/harness/sealed.test.ts`, `test/harness/sealed-e2e.test.ts`, `test/harness/callbacks.test.ts` |
| Tune loop           | One command that runs in under a minute                                   | v1      | `test/harness/loop.test.ts`                                                                        |
| Tune loop           | A tries log                                                               | v1      | `test/harness/tries.test.ts`                                                                       |
| Tune loop           | Sweeps inside size budgets                                                | later   |                                                                                                    |
| Quantize and export | int6 weights in the weights format                                        | v1      | `test/kit/quant.test.ts`, `test/kit/weights.test.ts`                                               |
| Runtime             | `loadModel` on WebGPU and CPU (section 9)                                 | v1      | `test/runtime/load.test.ts`, `test/gpu/model.test.ts`                                              |
| Parity              | Trainer, CPU and WGSL agree (section 10)                                  | v1      | `test/harness/parity.test.ts`, `test/gpu/*.test.ts`                                                |
| Ship                | `gpu-engine build`: one module that imports nothing, and its declarations | v1      | `test/harness/build.test.ts`, `test/harness/scaffold.test.ts`                                      |
| Ship                | Size check with the weights included                                      | v1      | `test/harness/ship.test.ts`                                                                        |
| Ship                | Package check: zero dependencies, only allowed files                      | v1      | `test/harness/ship.test.ts`                                                                        |
| Ship                | MODEL_CARD and RESULTS generated from the promoted report                 | v1      | `test/harness/report.test.ts`, `test/harness/promote.test.ts`                                      |
| Ship                | CI runs the gate in verify mode with strict shell flags                   | v1      | `test/harness/scaffold.test.ts`, `test/harness/promote.test.ts`                                    |
| Agent support       | Scaffolded AGENTS.md, docs (section 12)                                   | v1      | `test/harness/scaffold.test.ts`, `test/docs.test.ts`                                               |

Every v1 row is built. "Proven by" names the test files that check it; `pnpm test` runs them, and `pnpm test:gpu` runs `test/gpu`.

Every command but `new` loads the package first: the one `*.model.ts` and the one `*.eval.ts` in the folder, each imported with a plain dynamic import. No such file is `PROJECT_FILE_MISSING`, two are `PROJECT_FILE_AMBIGUOUS`, a default export that did not come from `defineModel` or `defineEval` is `PROJECT_EXPORT_INVALID`, and a file that throws while it is imported is `PROJECT_IMPORT_FAILED` with the file and the error's message (a `DEFINE_*` error thrown by `defineModel` or `defineEval` keeps its own code). The files the harness keeps for itself, `tries.jsonl` and `.gpu-engine/candidate.json`, are read against their schemas: a row or file that does not parse, or has another shape, such as a line a killed `loop` left half-written or a candidate written by an older version, is `PROJECT_STATE_INVALID` with the file and line, never a bare parse error.

### Datasets

`defineDataset({ seed, minSize, generate? })` describes a model's data. Every command that trains runs the data step first: generate, check, record.

- Generate. `generate.<set>` is `(random) => examples`. The harness runs the generator of each set whose folder holds no file, with `random = createRandom((seed + j * 2654435769) mod 2^32)` where `j` is 0 for train, 1 for dev and 2 for test, and writes one `JSON.stringify(example)` per line to the set's pattern with `*` read as `main` and `?` as `0`, such as `data/train/main.jsonl`. A folder that holds any file is never written, and the write creates the file or fails, so an existing set, above all the test set, is never rewritten. The same seed writes the same bytes. Writing the test set is not a read: nothing the generator returns reaches the command. Each generator is optional: a set without one is never generated, and its empty folder is `DATA_SET_MISSING`. The test generator has done its work once the first `loop` wrote the test set, and at level 3 it MUST be gone, since the generator and `seed` rebuild the sealed rows without the key (section 7, Level 3).
- Stale generators. A generator runs only into an empty folder, so an edit to it would otherwise be ignored and the loop would keep training on the old rows. So the data step (in `loop`, `promote` and `promote --seal`) runs the train and dev generators again in memory and compares the text they return now with the generated file, the one named by the set's pattern as above. A difference is `DATA_GENERATOR_CHANGED` with the file, the lock is not recorded, and the command exits 1 before training. A set whose generated file does not exist (its folder holds only other files) is not compared. While a set has a generator, its generated file is the generator's output: to edit rows by hand, put them in another file of the set or remove the generator. The test generator is never run again and never compared: the test set is written once. `doctor` runs no generator, so it does not make this check.
- Regenerate. `gpu-engine loop --regenerate train`, `dev` or `train,dev` accepts a generator change: before the data step it rewrites the generated file of each named set from its generator (the folder's other files stay) and deletes that set's entry from `data.lock.json`, so the data step records it again once every check passes. A named set without a generator, or `test`, is `CLI_FLAG_INVALID`; the test set is never regenerated. A candidate trained before is stale afterwards, and a promoted dev floor now measures another dev set.
- Check. The checks in section 7, each a pure function over hashes, counts and fingerprints. `minSize.<set>` is the least number of rows in each file of that set. A row's `vocab` lists its words that no two sets may share, such as the unit words when the test units must be unseen. Vocabulary is a declared row field, like `group`, and not a function: the checks run on the test set without calling any code the package supplies, so no user function ever receives a test row outside `promote` (section 8).
- Record. When every check passes, each set without an entry in `data.lock.json` gets one.
- Table. A `retrieve` head scores against `eval.table`, a JSONL file of `{ "id": string, "text": string }` rows outside the three set folders. It is an input, not a split: no overlap, group or vocabulary check compares it with the sets. The checks need it: no `eval.table` with a `retrieve` head, or no file there, is `DATA_SET_MISSING`; a row that is not JSON with a non-empty string `id` and a string `text`, or whose `id` an earlier row already used, is `DATA_ROW_INVALID`; and every gold id in train and dev must name a row, else `DATA_LABEL_UNKNOWN`. The lock records its SHA-256 and row count under `table`, recorded and compared like a set's files, so a change is `DATA_HASH_CHANGED`. The candidate and the report record that hash too, so a table changed after `loop` leaves the candidate stale and a table changed after `promote` fails the report checks, even when its lock entry was deleted and recorded again. Every command that loads the package reads it (`loadProject`), so scoring needs no data step.

`data.lock.json` records, per set, the SHA-256 and row count of each file; the test entry also keeps the test set's fingerprints (section 7, Reads and digests):

```json
{
  "train": { "files": { "data/train/main.jsonl": { "sha256": "<64 hex>", "examples": 48 } } },
  "dev": { "files": { "data/dev/main.jsonl": { "sha256": "<64 hex>", "examples": 16 } } },
  "test": {
    "files": { "data/test/main.jsonl": { "sha256": "<64 hex>", "examples": 16 } },
    "fingerprints": { "inputs": ["<16 hex>"], "groups": ["<16 hex>"], "vocabulary": ["<16 hex>"] }
  }
}
```

- The harness never rewrites an entry, except that `loop --regenerate` deletes the entries of the sets it rewrites. When a set's files differ from its entry (a hash, a file added or removed), every run reports `DATA_HASH_CHANGED`. To accept a change, delete that set's entry by hand and rerun. A `retrieve` package adds `"table": { "files": { "data/table.jsonl": { "sha256": "<64 hex>", "examples": 20 } } }`, which follows the same rule.
- At level 3 the test entry names the sealed files instead, each with a `plaintext` field (section 7, Level 3).
- When every test file matches its recorded hash, the checks take the test set's counts and fingerprints from the lock, and rows the digest cannot decode are not reported. A test set the guard cannot decode, or that is out of reach at level 3, is still checked against the other sets without a read. Train and dev fingerprints are computed from their files on every run.
- The recorded vocabulary fingerprints come from the test rows' `vocab` fields, so they change only with the test files.

### Scores

Set and baseline names such as `__proto__` count like any other name. A score table has one column per named set (one file is one set, named after the file without `.jsonl`) and one row per method: the model, each baseline in `baselines`, and the oracle. For each example the reference is `expect` when the row has one, else `decode(gold, input)`; the model scores `metric(decode(output, input), reference)`, where `output` is what the head decodes from the CPU forward pass on the weights; a baseline scores `metric(baseline(input), reference)` and the oracle `metric(decode(gold, input), reference)`. Without `decode`, the head output and the gold are used as they are. For a `retrieve` head the gold ids first become the head's output shape, the ranking a perfect model gives: the gold rows in gold order with score 1, then every other row in table order with score 0. So `decode` and `metric` see the same shape for the model and the gold, and `(raw) => raw[0].id` decodes both to the top row. The table rows are encoded once per scoring call with the weights being scored: one call covers every named set it scores, so the score table for a split, the trainer's dev score and `loop --fail` each encode the table once. Promotion scores each test set in a call of its own. A set's score per method is the mean over its examples. The dev score is the mean of the model's scores over the dev sets. The model is always scored on its quantized weights, so a float score is never reported.

### Loop

`gpu-engine loop [--log "<idea>"] [--status kept|dropped] [--regenerate train|dev|train,dev]` runs one try:

1. The level 1 scan (section 7). Any finding is printed and the loop exits 1.
2. The data step (Datasets), after `--regenerate` rewrote its sets. Any diagnostic, `DATA_GENERATOR_CHANGED` included, is printed and the loop exits 1 before training.
3. Training on every train set together, with the dev score as the trainer's dev scorer, so each seed's `best` checkpoint is the one with the best dev score. When a seed finishes, the loop prints one progress line for it: `train: seed <seed> done (<i>/<n>), best dev <score> at epoch <epoch>, <steps> steps, <seconds> s, stopped by epochs|budget`.
4. The candidate is written to `.gpu-engine/`, replacing the last one: `candidate.bin` (the weights file of the chosen checkpoint, the best checkpoint of the best seed), `candidate.json`, and `checkpoints/seed-<seed>-best.bin` and `checkpoints/seed-<seed>-last.bin` for every seed. `candidate.json` holds `{ at, commit, dirty, definition, weights, data, seeds, seed, checkpoint, steps, trainSeconds, stoppedBy, devBySeed, dev, devScore, devSpread, brotliBytes, macsPerToken }`, with `weights` the SHA-256 of `candidate.bin`, `data` the SHA-256 of every train, dev and test file from `data.lock.json`, plus a `table` entry with the table's SHA-256 for a `retrieve` head, and `dev` the dev score table. `promote` refuses a candidate whose definition hash or data hashes, the table's included, no longer match (`PROMOTE_CANDIDATE_STALE`); the hashes are compared file by file, so the order of the keys in `candidate.json` does not matter. A `candidate.json` that does not parse or lacks a field is `PROJECT_STATE_INVALID`, and running `loop` again replaces it. The two files are one candidate. Replacing it removes `candidate.json` before anything else in `.gpu-engine/` changes and renames the complete temporary metadata file to `candidate.json` after writing `candidate.bin`, so a `loop` that stops partway leaves no candidate (`PROMOTE_CANDIDATE_MISSING`), never the last candidate's metadata beside new weights. `loop --fail` and `promote` read `candidate.bin` before `candidate.json`, and a `candidate.bin` whose SHA-256 is not `weights` is `PROJECT_STATE_INVALID`. A `candidate.json` written before candidates recorded `weights` is still read, without that check, and the next `loop` removes it before it touches `candidate.bin`.
5. The dev table and the gate lines are printed. When a seed diverged (Trainer, section 5), one line `note: training diverged on seed <s> at step <k>, ...` names every such seed with its step and the fix (lower `train.learningRate`, raise `warmup`), before the table.
6. One row is appended to `tries.jsonl`, with `diverged` when a seed diverged.
7. The loop exits 0 when every gate line passes and 1 otherwise. The candidate and the try are written either way.

`gpu-engine loop --fail [--set <name>]` trains nothing and appends no try. After the data step it scores the candidate on dev, or on the one dev set `--set` names, and prints every dev example where the model scores below the oracle, with its input, the reference and the model's result. It exits 1 with `PROMOTE_CANDIDATE_MISSING` when there is no candidate and with `PROMOTE_CANDIDATE_STALE` when the candidate is stale. It never prints a test example: the test set is not read.

`gpu-engine loop --mark kept|dropped` trains nothing and appends no try. It records the decision on the last try once its dev score is known: it sets the `status` of the last row of `tries.jsonl` when that status is `null`, and leaves every other row and field as it was. With no try, or when the last try already has a status, it exits 1 with `CLI_FLAG_INVALID` and changes nothing. It takes no other `loop` flag but `--dir`.

### Tries log

`tries.jsonl` is append-only, one row per try, with this closed key list. The one edit is `loop --mark`, which sets a `null` status of the last row once:

```json
{
  "at": "2026-11-21T12:00:00.000Z",
  "commit": "<git HEAD, or none>",
  "dirty": false,
  "idea": "<--log, or an empty string>",
  "status": "kept | dropped | null",
  "definition": "<definition hash>",
  "seeds": [1, 2, 3],
  "dev": { "<dev set>": 0.94 },
  "devScore": 0.94,
  "devSpread": 0.01,
  "brotliBytes": 1234,
  "macsPerToken": 900,
  "trainSeconds": 4.2,
  "gate": "pass | fail"
}
```

Each row is one line ending in a line break. When the file's last row has no line break, such as a row written by hand or by another tool, the next row starts on a new line, and the last row keeps its bytes. A half-written line stays on its own line, where it is still `PROJECT_STATE_INVALID`.

`diverged` is the one optional key: present only on a try where a seed diverged, it maps each such seed to the step where its loss stopped being finite, such as `{ "2": 14 }`. `dirty` is true when the working tree has uncommitted changes, read after the data step, so a generated or regenerated data file that is not committed counts. The package's own `tries.jsonl` and `reads.jsonl` do not count: every command appends to them, so they would make every try dirty. `devSpread` is the highest minus the lowest seed's best dev score, 0 for one seed. `brotliBytes` is the weights file of the candidate compressed with Brotli at quality 11. A row with a key outside the list, or without a key of the list other than `diverged`, is refused, and a row with a key matching `/test/i` at any depth is refused with `DATA_TEST_PRINTED`, so a try can never carry a test score.

### Gate

`gate.json` is `{ level, promoted }`, with `promoted` null until the first promotion and then `{ at, commit, weights, definition, dev: { <set>: score }, test: { <set>: score } }`. A package without the file is at level 2 with nothing promoted; a file that does not parse is `GATE_FILE_INVALID`. The gate is a list of lines, each passing or failing with a code:

| Line   | Passes when                                                                                                                  | Code                     |
| ------ | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------ |
| Floor  | One per scored set: the model's score is at least the promoted score minus `gate.noise`. A set with no promoted score passes | `GATE_FLOOR_FAILED`      |
| Floor  | A promoted set that has no score now fails, so removing a set cannot skip its floor                                          | `GATE_FLOOR_FAILED`      |
| Budget | The Brotli bytes of the weights file are at most `budgets.brotliBytes`                                                       | `BUDGET_BYTES_EXCEEDED`  |
| Budget | `macsPerToken` is at most `budgets.macsPerToken`                                                                             | `DEFINE_BUDGET_EXCEEDED` |
| Data   | Every train, dev and test file matches its hash in `data.lock.json`                                                          | `DATA_HASH_CHANGED`      |

`loop` gates the dev sets and `promote` the dev and test sets. On the first promotion every floor line passes. A score at exactly the floor passes. The floor line prints the seed spread next to `noise`: a spread wider than `noise` means the floor is inside the seed-to-seed variation.

### Promote

`gpu-engine promote` turns the candidate into the promoted model. It does not train.

1. At level 3, the CI and key checks before anything else (section 7, Level 3). Then the level 1 scan and the data step, as in `loop`. Any finding is printed and `promote` exits 1.
2. The candidate must be fresh: `PROMOTE_CANDIDATE_MISSING` without one, `PROMOTE_CANDIDATE_STALE` when its definition hash or its data hashes (a `retrieve` head's table included) no longer match the package. Nothing is read before this passes.
3. Every gate line that needs no test row, before the read: the candidate's weights file is scored on dev, then the dev floors, both budgets and the data line (Gate). When one fails, `promote` prints the dev table and those lines, reads nothing, writes nothing and exits 1, so a promotion that cannot pass costs no read.
4. One counted read of the test set (section 7, Reads and digests). Rows whose gold does not fit the head are `DATA_ROW_INVALID` or `DATA_LABEL_UNKNOWN`, with the set and the count of rows, by the same rules the data step applies to train and dev: for a `retrieve` head every gold id must name a row of the table, else `DATA_LABEL_UNKNOWN`. These diagnostics are scanned like every other string after the read (below).
5. The weights are scored on test (Scores). An error thrown by `metric`, `decode` or a baseline while a test set is scored, or raised as an unhandled promise rejection or an uncaught exception by the package's code from the read on, is `PROMOTE_SCORE_FAILED` with the set and its row count. The error's own message is dropped, since it can quote a test example. The package's output is muted (Output mute, below).
6. The gate lines for dev and test. When a line fails, `promote` prints the tables and the gate, writes nothing, and exits 1.
7. On a pass it writes `weights/<name>.bin` (the candidate's bytes), `src/weights.ts` (the same bytes as lowercase hex, `0-9a-f` only, so the generated text can never spell a word), `gate.json` (level kept, or 3 when the read decrypted sealed files; `promoted` replaced), `MODEL_CARD.md`, `RESULTS.md` and `report.json`, then prints the tables and the gate and exits 0. Each file goes first to a temporary file in `.gpu-engine/`; once all six are written they are renamed into place, `report.json` last. A promotion stopped before the renames changes none of them, and one stopped during them leaves the old `report.json`, which `--verify` then reports against the new files.
8. Last, after any read, pass or fail, it scans the files the promote workflow commits (section 7, Level 3): every file under `weights/`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md`, `RESULTS.md`, `reads.jsonl` and `tries.jsonl`, each file's path included, with the test file paths themselves left out. A line of `reads.jsonl` or `tries.jsonl` that holds a test input is removed; any other file that holds one is put back to its version at git `HEAD`, or deleted when `HEAD` has none. Any hit is `DATA_TEST_PRINTED` with the number of inputs and files, and `promote` exits 1. This catches test inputs the package's code wrote into those files itself while it ran.

Every string `promote` prints or writes after the read, error messages included, is first scanned for the test inputs. An input is found when its text, lowercased with runs of whitespace collapsed and trimmed, appears in the string normalised the same way, or in the decoded value of a JSON string literal inside the string, so an input with quotes, backslashes or line breaks is found after `JSON.stringify` escaped them. A literal is read from every quote in the string, so an unmatched quote in the text around the JSON does not hide one. Inputs shorter than 8 characters after normalising are not scanned: they cannot be told apart from the numbers and words a report holds anyway. A hit aborts with `DATA_TEST_PRINTED` and the number of inputs found, before anything is printed or written. The test set leaves `promote` as per-set aggregates only.

`gpu-engine promote --scan` runs step 8 in a process of its own, so it also catches what the package's code wrote after `promote` returned. It imports neither the model nor the eval file. It takes the test files from the test entry of `data.lock.json` at git `HEAD` (the working tree's lock outside git), opens them inside the guard, checks each against its locked SHA-256, decrypts them in memory at level 3, where it needs `CI` and the key as `promote` does, and logs one `digest` row: only the number of inputs found leaves the guard. It exits 0 when nothing was found, and 3 after a repair. It refuses, changing nothing, when the lock names no test file (`PROMOTE_SCAN_FAILED`) and, at level 3, outside CI or without a well-formed key (`PROMOTE_OUTSIDE_CI`, `SEAL_KEY_MISSING`, `SEAL_KEY_INVALID`): `promote` refuses the same way before its read, so no row was in memory. When it cannot open the test set (a missing or changed test file, a key that does not decrypt), it puts every file it would scan but `reads.jsonl` back to `HEAD`, keeps in `reads.jsonl` the lines `HEAD` has plus each other line that is a well-formed reads row (the seven fields of section 7, Reads and digests, each of its type, every file a test file the lock names, with or without `.enc`), prints the reason with its code and exits 3. Exit 0 and exit 3 are the only codes that confirm the files are safe to commit: the promote workflow commits after either, and fails after 3. Any other code (a refusal exits 1, and so does an error the scan stops on) leaves the files unconfirmed, so the workflow commits nothing and fails with that code.

Output mute. Before `promote` imports the model and eval files, it replaces every `console` method that prints, `write` and `end` on `process.stdout` and `process.stderr`, `process._rawDebug`, and the `node:fs` functions that write to a file descriptor (`write`, `writeSync`, `writev`, `writevSync`, `writeFile`, `writeFileSync`, `appendFile`, `appendFileSync`) for descriptors 1 and 2, so a reference the package's code saves when it loads is the replacement too. The `fs` replacements pass every other descriptor and every path through. Until the counted read the replacements pass output through. From the read on they write nothing and count each attempt, and `promote` prints its own lines past them. From the read on `promote` also takes the `unhandledRejection` and `uncaughtException` events: listeners added before are detached until the mute ends, and each event is counted and its error dropped unprinted. After it scores each test set, and again before it writes anything and before it returns, `promote` lets pending microtasks, `process.nextTick` callbacks and zero-delay timers run, so output and errors the package code deferred are counted too. Any print attempt from the read on is `DATA_TEST_PRINTED` with the number of attempts, naming the set when it came while that set was scored, any unhandled error is `PROMOTE_SCORE_FAILED` the same way, nothing the package code tried to print is shown, and `promote` exits 1. An attempt or an error after the promotion was written still turns the exit code to 1. The `gpu-engine` process keeps the replacements and the error listeners until it exits: an attempt after `promote` returned prints `DATA_TEST_PRINTED`, an error `PROMOTE_SCORE_FAILED`, and either sets the exit code to 1. Called through the API (`runPromote`), `promote` restores the originals and the listeners when it returns.

### Report

`report.json` holds what the promotion measured, aggregates only:

```json
{
  "name": "<model name>",
  "date": "<ISO time of the promotion>",
  "commit": "<git HEAD, or none>",
  "definition": "<definition hash>",
  "weights": { "sha256": "<64 hex>", "bytes": 1234, "brotliBytes": 1000 },
  "params": 900,
  "macsPerToken": 900,
  "train": {
    "seeds": [1, 2, 3],
    "chosenSeed": 2,
    "checkpoint": "best",
    "steps": 600,
    "seconds": 4.2,
    "devBySeed": { "2": 0.94 }
  },
  "data": { "train": { "data/train/main.jsonl": { "sha256": "<64 hex>", "examples": 48 } }, "dev": {}, "test": {} },
  "dev": { "<dev set>": { "examples": 16, "model": 0.94, "baselines": { "rules": 0.9 }, "oracle": 1 } },
  "test": { "<test set>": { "examples": 16, "model": 0.93, "baselines": { "rules": 0.9 }, "oracle": 1 } },
  "gate": [{ "name": "floor dev main", "pass": true, "detail": "<as printed>" }],
  "testReads": 1,
  "level": 2
}
```

`train.seeds` and `train.chosenSeed` take any safe integer, negative ones included, the same rule as `train.seeds` in `defineEval` and `seeds` and `seed` in `candidate.json`. `data` is the `data.lock.json` entry of every file at promotion. A `retrieve` head adds `"table": { "data/table.jsonl": { "sha256": "<64 hex>", "examples": 20 } }`, its lock entry, and the model card's data table lists it as `table`. A report written before reports recorded the table has no `table`, and its table is not compared. `testReads` is the number of `examples` rows in `reads.jsonl` after this promotion's read. `MODEL_CARD.md` and `RESULTS.md` are rendered from the report by pure functions (`renderModelCard(report, parity, definition)`, `renderResults(report)`), so `--verify` can regenerate them. The model card states the level and the test read count, and names the weights the scores come from: int6 when the definition has `quant`, float32 when it has none. Until `parity.json` exists for these weights (its `weights` is the report's weights SHA-256), it says parity has not run. Once it does, the card names the adapter, says when parity and speed figures come from a software adapter, with the rasterizer when the adapter name has one (`software adapter (llvmpipe)`), states the real GPU run as `parity.json` records it (`not run` until one is), and states `Real browser: not run`, since parity runs in Node.

### Verify

`gpu-engine promote --verify` is the CI gate. It reads no test data: the data checks take a digest, as in every other command, and nothing else touches the test files. It writes nothing but the digest row in `reads.jsonl`. It runs every check below, prints each failure with its code, and exits 1 when any fails.

| Check                                                                                                                                                                                     | Code                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| The level 1 scan                                                                                                                                                                          | `DATA_TEST_READ`                                                       |
| `report.json` exists and parses                                                                                                                                                           | `VERIFY_REPORT_INVALID`                                                |
| The section 7 data checks, and every train, dev and test file in `data.lock.json` has the hash `report.json` recorded (section 7, Level 3, for a report written before the seal)          | `DATA_*`, `DATA_HASH_CHANGED`                                          |
| The model file hashes to the report's `definition`                                                                                                                                        | `WEIGHTS_DEFINITION_MISMATCH`                                          |
| `weights/<name>.bin` has the report's SHA-256, bytes and Brotli bytes                                                                                                                     | `VERIFY_WEIGHTS_CHANGED`                                               |
| Re-scoring the committed weights on dev gives the report's dev table exactly                                                                                                              | `VERIFY_SCORE_CHANGED`                                                 |
| `gate.json` has the report's level, or level 3 over a report written before the seal, and its `promoted` entry has the report's time, commit, weights, definition and model score per set | `VERIFY_SCORE_CHANGED`                                                 |
| The budgets and the dev floors (Gate)                                                                                                                                                     | `BUDGET_BYTES_EXCEEDED`, `DEFINE_BUDGET_EXCEEDED`, `GATE_FLOOR_FAILED` |
| `reads.jsonl` has at least `testReads` rows of kind `examples`                                                                                                                            | `VERIFY_READS_MISSING`                                                 |
| `MODEL_CARD.md`, `RESULTS.md` and `src/weights.ts` regenerate byte-identical                                                                                                              | `VERIFY_FILE_STALE`                                                    |

When the report records a `table`, the data check compares the table's hash in `data.lock.json` with it the same way (`DATA_HASH_CHANGED`), and so does doctor's report check.

A model file changed after the promotion fails verify with `WEIGHTS_DEFINITION_MISMATCH`: the committed weights no longer belong to the committed model, so CI fails until the tuned model is promoted. That state is expected while tuning; the fix is to promote once when the tuning is done, not after every try.

Verify cannot re-measure the test scores without a read, so it checks that the report, `gate.json` and the generated files agree on them. An edit to all of them together shows only in the repository history.

### Build

`gpu-engine build` (a package's `npm run build`) writes what the package ships. It drops a module's hashbang (`#!` at the start of the file) and its `//# sourceMappingURL=` comments, which point at files the bundle does not ship; the same text inside a string or a template stays. To keep shipped models small, it also drops ordinary `// ` line comments from the model’s own modules, preserving copyright and licence notices and leaving dependency comments alone.

It loads the package like every other command, then:

1. For a `retrieve` head, it reads the table the eval names (`table`, the file the data step locks and `promote` scores against) and writes its rows to `src/table.ts`, one `JSON.stringify({ id, text })` per line, so the shipped entry imports the table the harness evaluated. A line that is not a `{ id, text }` row is `DATA_ROW_INVALID`, and a missing table `DATA_SET_MISSING`.
2. It bundles `src/index.ts` and everything it imports into `dist/index.mjs`: one ES module that imports nothing and runs in browsers and in Node. It strips the types of `.ts` files with Node's `stripTypeScriptTypes`, resolves installed packages through their `exports` (`browser`, `import`, `default`) to their real paths, so a package that two links reach (pnpm links a workspace package into each folder that depends on it) is bundled once, and wraps each module in a function in import order, so names never collide. It reads `import` and `export` with a tokenizer (the one the ship check uses), not by line: every static form, destructuring exports such as `export const [a, b] = pair`, and minified code all bundle, and text in comments, strings and templates is never taken for syntax. A dynamic `import()` in the package's own modules, an import with attributes, a JSON file, a Node built-in, an absolute path and an import cycle are `BUILD_SOURCE_UNSUPPORTED` (a relative dynamic `import()` with a string literal inside an installed package is inlined into the single-file bundle, so shipped models still import nothing, and its module runs once, on the first call of that `import()`). The bundle reads each module's exports once, so it cannot follow a later assignment the way an ES module import does: an export that a top-level `let` or a `var` at any depth holds (a `var` in a block is module scope) in the package's own modules (not under `node_modules`) is `BUILD_SOURCE_UNSUPPORTED`; a string or a property key named `let` or `var` declares nothing, and an installed package is bundled as it is. Node parses the bundle as a module, without running it, before anything is written; a module that fails inside the function that wraps it, which is a top-level `await`, is `BUILD_SOURCE_UNSUPPORTED` naming that module. A path or package that does not resolve is `BUILD_IMPORT_UNRESOLVED`. An installed package whose `package.json` has `"sideEffects": false` says that running its modules does nothing but define their exports, so a module of such a package that nothing in the bundle reads from is left out, as other bundlers do; every import is still resolved and checked, and every module of the package itself and of any other installed package is kept. gpu-engine declares it, and packs `defineModel`, `defineEval`, the builders and their diagnostics in a chunk of their own, so a model that imports only `loadModel` ships without them. The code that only a retrieve head runs (checking, encoding and sharing the table, and scoring and ranking its rows) is a chunk of its own too, and a package whose definition has another head ships without it: the bundle runs the package's own model, so a retrieve model's weights loaded through the same bundle fail the load with `RUN_HEAD_MISSING`, with or without a `table`. The build finds that chunk as `dist/retrieve.mjs` of the installed gpu-engine, and every export of it is a function; milestone M4 checks that a packed gpu-engine has it and that only a retrieve package ships its code. The module starts with one `/*! ... */` comment that carries the licence of every bundled package (`LICENSE`) and the copyright lines of the third-party code it adapts (`THIRD_PARTY_NOTICES.md`), so the MIT notices ship with the code. gpu-engine's own `dist/` is minified when it is packed, so the runtime in every shipped model is minified; the package's own modules are bundled as written.
3. It writes `dist/index.d.mts`, the declarations of every export of `src/index.ts`, from TypeScript's checker: the package's `typescript`, else the one gpu-engine finds, with the package's `tsconfig.json`. Its options apply as the package sets them, so a package whose own `tsc` passes with emit options such as `declarationMap` or `composite` builds, and an error its `tsc` reports from declaration emit stops the build; only `composite` and `incremental` are turned off and `noEmit` on, since the check starts from `src/index.ts` and writes nothing. Every type an export uses is declared in the same file by its name, gpu-engine's types included, so an app that installs the package with no other dependency typechecks with `strict` and `skipLibCheck: false`; types of the TypeScript standard library stay references. A conditional or a mapped type declares the names its branches use, and an anonymous `export default` is declared as `_default` (or `_default1`, `_default2` and so on when another declaration has that name) and exported as `default`. An anonymous default export re-exported under another name (`export { default as x } from './m.ts'`, or an imported default exported as `x`) is `BUILD_SOURCE_UNSUPPORTED`, since the bundle would export it as `x` and the declarations as `default`; the default needs a name where it is declared. Without TypeScript, with a type error in the package's own files, or with an export it cannot declare (a class, an enum or a namespace), the build is `BUILD_TYPES_FAILED`. The written file is then typechecked on its own, as an app would (`strict`, `skipLibCheck: false`, the ES2023 and DOM libraries); when it does not typecheck, such as a key that is a symbol the package does not export, the build is `BUILD_SOURCE_UNSUPPORTED`, so the file it writes always typechecks.

It prints each file it wrote with its bytes and Brotli bytes, writes nothing else, and exits 1 on any failure: with the diagnostic, before writing `dist/`, for each diagnostic above, and with the file system's error when writing `dist/` fails.

Writing `dist/`: a file that exists and cannot be opened for writing, such as a directory or a read-only file, fails the build before either file changes, as a write to it would. Each file is then written in full to a temporary file in the folder of its target (the file a symbolic link names, so `dist/` or a file in it may link to another file system), named `.<file>.<random>.tmp` so it never takes an existing file's name or another build's; once both are written, they are renamed into place, `dist/index.mjs` first. A write that fails before the renames, such as a full disk, changes neither file, removes the temporary files and leaves the rest of `dist/` as it was. The two renames are not one transaction: a build stopped or failing between them leaves the new `dist/index.mjs` beside the old `dist/index.d.mts` until the next build succeeds. Rebuilding a regular file preserves its read, write and execute permissions, and a new file uses the normal creation permissions. A symbolic link stays in place even if its target must be created, and other hard links to a replaced file retain its previous contents. A scaffolded `package.json` exports `dist/index.mjs` with `types` pointing at `dist/index.d.mts`.

A subpath such as `pkg/foo` resolves as Node resolves it: an `exports` key that names it exactly, else the `*` pattern with the longest text before its `*`, then the longest pattern, with `*` in the target replaced by the matched text; a package that exports only subpaths has no `.`. A path or package that does not resolve is `BUILD_IMPORT_UNRESOLVED`, and so is a subpath the package does not export, one whose target is `null`, an `exports` that mixes subpath keys with conditions, and a target or matched text that leaves the package (a target that does not start with `./`, or a segment that is empty, `.`, `..` or `node_modules`).

### Ship

The packed model's TypeScript declarations preserve every overload of a declared or inherited method, including generic signatures. An optional method stays optional, so a consumer of `run?(x: string): number; run?(x: number): string` can call either `run?.('cat')` or `run?.(1)`.

The shipped model is one module that imports nothing, with its declarations: `gpu-engine build` bundles `src/index.ts`, the gpu-engine runtime and the promoted weights into `dist/index.mjs` and writes `dist/index.d.mts` (Build). The ship checks look at the package the way npm would publish it. `gpu-engine doctor` runs them when the package has a `dist/` folder; CI builds first, so they run on every push. They read `package.json`, the files `npm pack --dry-run --json --ignore-scripts` lists and `weights/<name>.bin`, and write nothing. On Windows, where `npm` is the batch file `npm.cmd` that only a shell runs, the same command runs through the shell.

Generated interfaces preserve declared and inherited member keys. Well-known symbols such as `[Symbol.iterator]` retain their identity, including on methods. String keys remain strings. A symbol that the generated declarations cannot name gives `BUILD_SOURCE_UNSUPPORTED`.

| Check                                                                                                                                                                                                                                                                                                                                                                                                                 | Code                    |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| `package.json` exists and parses, and `npm pack --dry-run --json` lists the packed files                                                                                                                                                                                                                                                                                                                              | `SHIP_PACKAGE_INVALID`  |
| `package.json` has no `dependencies`, `peerDependencies`, `optionalDependencies`, `bundleDependencies` or `bundledDependencies` field, and no packed `.js`, `.mjs` or `.cjs` file loads a module: a static `import`, an `export ... from`, or an `import('x')` or `require('x')` call with a string, found by a tokenizer that skips comments, strings, template text and regular expressions and reads minified code | `SHIP_DEPENDENCY_FOUND` |
| Once `weights/<name>.bin` exists, a packed file holds it as lowercase hex, so the build includes the promoted weights                                                                                                                                                                                                                                                                                                 | `SHIP_BUILD_STALE`      |
| When `report.json` records a `table`, that file still has the recorded SHA-256 and a packed file holds its rows as the build writes them, so the shipped table is the one the promotion scored                                                                                                                                                                                                                        | `SHIP_BUILD_STALE`      |
| Every packed file is `package.json`, which npm always packs, or a path listed in `ship.files`                                                                                                                                                                                                                                                                                                                         | `SHIP_FILE_NOT_ALLOWED` |
| The Brotli bytes (quality 11) of every packed file but `package.json`, summed, are at most `ship.brotliBytes`                                                                                                                                                                                                                                                                                                         | `SHIP_SIZE_EXCEEDED`    |

`ship.files` holds exact paths, such as `dist/index.mjs` and `dist/index.d.mts`. Without `ship` in the eval file the last two checks do not run, and doctor says so in a note.

The repository's CI runs the gate in verify mode in a `gate` job, under `set -euo pipefail`: it builds gpu-engine, then in every `examples/*` folder with a `report.json` it builds the example, runs `gpu-engine doctor` (so the ship checks run) and `gpu-engine promote --verify`. A folder without a report is skipped, and no examples at all pass. A scaffolded package's own workflow does the same for itself (section 12).

### Doctor

`gpu-engine doctor` runs every check that needs no training and no test read. It prints each finding with its code, why and fix, a `pass` or `note` line for every check that has nothing to report, and exits 1 on any finding, 0 when there is none.

| Check                                                                                                                                                                                                                                                                                                                  | Runs when                                                | Code                                                                                                                                        |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| The model and eval files load, with the definition-time checks (section 5)                                                                                                                                                                                                                                             | Always. A package that does not load stops here          | `PROJECT_*`, `DEFINE_*`                                                                                                                     |
| The level 1 scan                                                                                                                                                                                                                                                                                                       | Always                                                   | `DATA_TEST_READ`                                                                                                                            |
| The section 7 data checks, the lock included, with a digest of the test set                                                                                                                                                                                                                                            | Always                                                   | `DATA_*`                                                                                                                                    |
| `gate.json` parses                                                                                                                                                                                                                                                                                                     | The file exists                                          | `GATE_FILE_INVALID`                                                                                                                         |
| The Brotli bytes of the promoted weights are within `budgets.brotliBytes`                                                                                                                                                                                                                                              | `weights/<name>.bin` exists                              | `BUDGET_BYTES_EXCEEDED`                                                                                                                     |
| The report agrees with the package: it parses, the model file hashes to its `definition` (else a note, below), the weights file has its SHA-256 and sizes, the lock has its data hashes, `gate.json` has its level and promoted entry, `reads.jsonl` its read count, and the generated files regenerate byte-identical | `report.json` exists, or `gate.json` records a promotion | `VERIFY_REPORT_INVALID`, `VERIFY_WEIGHTS_CHANGED`, `DATA_HASH_CHANGED`, `VERIFY_SCORE_CHANGED`, `VERIFY_READS_MISSING`, `VERIFY_FILE_STALE` |
| The ship checks (Ship)                                                                                                                                                                                                                                                                                                 | The package has a `dist/` folder                         | `SHIP_*`                                                                                                                                    |
| The level 3 checks (section 7)                                                                                                                                                                                                                                                                                         | `gate.json` is at level 3                                | `SEAL_PLAINTEXT_FOUND`, `SEAL_LOCK_INVALID`, `SEAL_WORKFLOW_MISSING`, `SEAL_GENERATOR_FOUND`                                                |

Doctor writes no data file and no lock entry, and runs no generator: the only file it changes is `reads.jsonl`, where the guard's digest appends its `digest` row like every other guard call. It calls no function the package supplies (no metric, decode, baseline or generator), so no package code sees any row (section 8). That is why it does not re-score dev; `promote --verify` does.

A model file that no longer hashes to the report's `definition` is a note, not a finding: after a promotion every change to the model makes it so, and doctor must not push an agent to spend a test read after each try. The note names both hashes and says that `promote --verify`, and so CI, fails with `WEIGHTS_DEFINITION_MISMATCH` until the tuned model is promoted once. In that state doctor does not compare `MODEL_CARD.md`, which renders parts of the model file; every other report check runs.

A fresh package passes. A set whose folder holds no file at all, in a package whose `defineDataset` declares generators, is not missing: doctor prints a note that `loop` will generate it and reports no `DATA_SET_MISSING` for it. A set without an entry in `data.lock.json` gets a note that `loop` records it once every check passes. A check this version cannot run yet is skipped with a note, never a crash.

### Inspect

`gpu-engine inspect "<text>"` shows what the model does with one input, in this order:

1. The tokens of `tokenize(text)` with their offsets, and how many fall after `input.max`.
2. The feature rows of each kept token, per feature row in definition order: the embedding row of each slot, `-` for an empty one.
3. The raw output: the logits the forward pass returns, one per label for each token of a `tag` head, one per label or output for a `pooled` head, one per table row for a `retrieve` head.
4. The decoded result: the head output and `decode(output, text)`, or the head output alone when the eval has no `decode`.
5. The backend that ran.
6. The reason that chose it.

Before the raw output it prints the weights file it runs with its byte length, and `definition:` with the definition hash the file carries, the hash `report.json` and `tries.jsonl` record; when the model file hashes to another value, the line names that hash too. It runs the weights that belong to the model file: the candidate from the last `loop` when the definition hash it carries is the model file's, else `weights/<name>.bin` when that one's is. The candidate comes first because it is what the loop is tuning; when its bytes are the promoted file's (as right after `promote`), the line names the promoted file. When nothing is promoted it prints a note saying so. When neither file was trained from the model file, it runs the candidate, else the promoted file, and exits 1 with `WEIGHTS_DEFINITION_MISMATCH`, whose fix says that a changed model is expected while tuning: run `loop`, and promote once when done. Without either file it exits 1 with `PROMOTE_CANDIDATE_MISSING`. It loads the file with `loadModel(bytes, { backend: 'auto', definition })` and no WebGPU entry point, so in Node the reason names `auto` rule 1 and the CPU runs. The text runs with every flag off. A `retrieve` model scores against the rows of `table`, read and checked with the data step's table rules: no table is `DATA_SET_MISSING` and a bad or repeated row is `DATA_ROW_INVALID`, each exiting 1 before the model runs. Inspect opens no data file but the table and takes no digest: the test set is not touched and `reads.jsonl` gets no row. It exits 0 when the run succeeds and 1 with the run's error otherwise.

## 7. Data splits and enforcement

Every model has three sets:

| Set   | Folder        | What it is for                                  |
| ----- | ------------- | ----------------------------------------------- |
| train | `data/train/` | What the model learns from                      |
| dev   | `data/dev/`   | What the loop tunes against, as often as needed |
| test  | `data/test/`  | Sealed. Only `promote` reads it                 |

Two sets are not enough. If the loop tunes against the set that produces the reported score, each kept try fits that set a little more, and the score moves without the model getting better.

For data that comes from logs over time, the split is by time: train on earlier windows, test on the latest.

The harness runs these checks:

| Check                                                                                     | When it runs        | Code                 |
| ----------------------------------------------------------------------------------------- | ------------------- | -------------------- |
| All three sets exist                                                                      | Before any training | `DATA_SET_MISSING`   |
| Each set meets a minimum size                                                             | Before any training | `DATA_SET_TOO_SMALL` |
| Every row is a JSON `{ input, gold }` row with gold in the shape of the head              | Before any training | `DATA_ROW_INVALID`   |
| Every gold label is one of the head labels                                                | Before any training | `DATA_LABEL_UNKNOWN` |
| No example appears in two sets, after normalising case and whitespace                     | Before any training | `DATA_SPLIT_OVERLAP` |
| No declared group, such as a schema, a site, a domain or a time window, is shared by sets | Before any training | `DATA_GROUP_SHARED`  |
| No declared `vocab` word is shared by sets                                                | Before any training | `DATA_VOCAB_SHARED`  |
| Each train, dev and test file's hash matches the one in `data.lock.json`                  | Every run           | `DATA_HASH_CHANGED`  |
| No command other than `promote` reads the test set                                        | Every run           | `DATA_TEST_READ`     |
| No report, log or comparison includes a test example or a test failure                    | Promotion           | `DATA_TEST_PRINTED`  |

Errors name the files and the count of offending examples. They MUST NOT print the examples.

The overlap, group and vocabulary checks compare fingerprints, so they count distinct shared values and name the files of both sets that hold them (every test file, since the digest does not say which). The test set's rows are checked through the digest, which counts the rows that do not decode (`DATA_ROW_INVALID`) and returns no labels: its labels are checked when `promote` reads it.

The test set is kept out of the loop at one of three levels:

| Level | Name                | How                                                                                                                                    |
| ----- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| 1     | Convention and lint | Code that names `data/test` fails the check, except the `sealed('data/test/...')` call in the eval file                                |
| 2     | Counted reads       | Every test read is logged, and the count appears in the model card                                                                     |
| 3     | Out of reach        | The test set is encrypted in the repository with a key only CI holds, or lives outside the working tree, and `promote` runs only in CI |

Levels 1 and 2 are on by default. Level 3 is one command to turn on. It is the only real guarantee against an agent that can read every file.

### Reads and digests

The checks above need facts about the test set before any training, while only `promote` may read it. The harness separates two ways of touching the test files:

- A read decodes examples: inputs, gold, `expect` or groups leave the guard as data a command can use. Only `promote` reads, and every read is counted.
- A digest opens the files inside the guard and returns only SHA-256 file hashes, row counts, the number of rows that do not parse, and fingerprints, and for `promote --scan` the number of test inputs found in the files it scans. Any command may ask for one. No text, label or score leaves it, and it calls no function the package supplies: a test row passed to user code (a metric, a decode, a baseline, any hook) would be a read.

A fingerprint is the first 16 hex characters of the SHA-256 of a string after lowercasing, collapsing runs of whitespace to one space and trimming. The digest fingerprints each example's input text, its `group` and each word in its `vocab`, all declared row fields, so the overlap, group and vocabulary checks compare fingerprints, never text. `data.lock.json` keeps them, so a command can check the test set against the other sets without opening it again.

How the harness enforces it:

- One module opens data files (`src/harness/io.ts`). It refuses any path inside `data/test/`, after resolving `..` and symbolic links, with `DATA_TEST_READ`. Only the guard (`src/harness/sealed.ts`) holds the handle that opens test files.
- Level 1: `doctor` and every `loop` scan the package's code files (`.ts`, `.mts`, `.cts`, `.tsx`, `.js`, `.mjs`, `.cjs`, `.jsx`, `.vue`, `.svelte`, outside `node_modules`, `dist`, `.git` and `.gpu-engine`) for `data/test`, with either slash, and for the segments `'data', 'test'` passed side by side. The only allowed occurrence is the `sealed('data/test/...')` call in a `*.eval.ts` file. Anything else is `DATA_TEST_READ` with the file and line.
- Level 2: every call to the guard appends one row to `reads.jsonl`: `{ at, kind, command, commit, files, examples, outcome }`. `kind` is `digest` or `examples`; `examples` is the number of rows the call touched; `outcome` is `ok` or `failed`. Only `examples` rows are reads. A read is refused, and not logged, unless the command is `promote` without `--verify`.

Limit: a fingerprint is a membership oracle. Someone who guesses a test input, group or vocabulary word can hash the guess and look it up in `data.lock.json`. Fingerprints never reveal an example nobody guessed, but they do confirm a guess. Level 3 does not remove this; it is the price of checking overlap without a read.

### Level 3

`gpu-engine promote --seal [--key-out <path>]` turns level 3 on. It runs once per package and trains nothing.

1. It refuses with `SEAL_GENERATOR_FOUND`, and writes nothing, while `defineDataset` declares `generate.test`: with that generator and `seed`, anyone can rebuild the sealed rows without the key. Remove the test generator from the eval file first, or move it to a script outside the package; the test set it wrote stays. It refuses with `SEAL_REFUSED`, and writes nothing, when `gate.json` is already at level 3, when a sealed file or `.github/workflows/promote.yml` already exists, or when the key path is inside the package or its git working tree or names a file that exists. The key path is `--key-out`, resolved against the package folder, and by default `~/.gpu-engine/keys/<model name>.key`.
2. The data step, as in `loop`. Any diagnostic is printed and it exits 1. After it, `data.lock.json` holds the test set's hashes and fingerprints.
3. It draws a 256-bit key and writes it to the key path as 64 lowercase hex characters and a newline, with mode 0600. The key is never printed.
4. The guard encrypts each test file with AES-256-GCM to the same path with `.enc` appended, such as `data/test/main.jsonl.enc`. A sealed file is the 8 ASCII bytes `GPUESEAL`, a 12-byte random nonce, the ciphertext and the 16-byte tag. The additional authenticated data is the plaintext file's path relative to the package, so a sealed file renamed to another path does not decrypt. A test file whose SHA-256 is not the lock's is `DATA_HASH_CHANGED`, and nothing is sealed. The guard logs one `digest` row in `reads.jsonl`.
5. The lock's test entry names the sealed files: each with the SHA-256 of its bytes, the row count, and `plaintext`, the SHA-256 of the file it replaces. The fingerprints are kept, so the overlap, group and vocabulary checks still run.
6. `gate.json` gets `"level": 3`, with `promoted` kept, and it writes `.github/workflows/promote.yml`.
7. It deletes the plaintext test files, prints the sealed files, the key path and how to store the key as a CI secret, and exits 0.
8. When the package is in a git repository whose history holds a plaintext file in the test folder under any name it ever had there, renamed and deleted files included, and those on a merged branch whose ref is gone (`git log --all --full-history -- <test folder>` lists a commit, with the sealed `.enc` files left out), it prints `SEAL_HISTORY_PLAINTEXT` with the number of those paths and commits. It is a warning: the seal stands and the exit code stays 0. Anyone with a clone can read those rows from history, so purge them from every branch and clone or replace the test set with rows never committed in plaintext (`docs/sealed-test-set.md`).

```json
"test": {
  "files": { "data/test/main.jsonl.enc": { "sha256": "<64 hex, of the sealed bytes>", "examples": 16, "plaintext": "<64 hex>" } },
  "fingerprints": { "inputs": ["<16 hex>"], "groups": ["<16 hex>"], "vocabulary": ["<16 hex>"] }
}
```

At level 3:

- The digest needs no key. It lists the sealed files (the test pattern with `.enc` appended) beside the plaintext ones and hashes their bytes without decrypting them. Their row counts come from the lock, and so do the fingerprints when every test file matches it. A plaintext test file is not in the lock, so it is `DATA_HASH_CHANGED` in every command. A lock without a test entry while sealed files exist is `SEAL_LOCK_INVALID`, and the data step records no entry: a sealed set's fingerprints cannot be computed without the key.
- `promote` runs only in CI with the key. When `gate.json` is at level 3 or a sealed file exists, it checks, before anything else, that the environment variable `CI` is `true` (`PROMOTE_OUTSIDE_CI`), that `GPU_ENGINE_TEST_KEY` is set and not empty (`SEAL_KEY_MISSING`), and that it is 64 hex characters (`SEAL_KEY_INVALID`). The counted read decrypts each sealed file in memory and never writes the plaintext. A key that does not authenticate a file is `SEAL_KEY_INVALID` with the file's name, and the read is logged with outcome `failed`. The report records the lock entries of the sealed files and level 3, and so does the `gate.json` a pass writes, even when it was missing or below level 3 before: a promotion read from sealed files is a level 3 promotion.
- `promote --verify` and `doctor` need no key. A report written before the seal keeps its level and the plaintext hashes. Over such a report they accept `gate.json` at level 3, and they compare each test file the report names with the `plaintext` hash of its sealed file, so `data/test/main.jsonl` against the entry of `data/test/main.jsonl.enc`. A report written at level 3 names the sealed files and compares directly.
- `doctor` runs the level 3 checks when `gate.json` is at level 3. They read and decrypt nothing: no plaintext file matches the test pattern (`SEAL_PLAINTEXT_FOUND`); the lock's test entry names exactly the sealed files, each with a `plaintext` hash (`SEAL_LOCK_INVALID`); `.github/workflows/promote.yml` exists and names `GPU_ENGINE_TEST_KEY`, `gpu-engine promote` and `gpu-engine promote --scan` (`SEAL_WORKFLOW_MISSING`); and `defineDataset` declares no `generate.test` (`SEAL_GENERATOR_FOUND`).

The promote workflow. CI has no candidate, since `.gpu-engine/` is not committed, so the workflow trains one. On manual dispatch it checks out the branch, installs the package, runs `gpu-engine loop --log "promote workflow"` and then `gpu-engine promote` with `GPU_ENGINE_TEST_KEY` from the repository secret of that name, then `gpu-engine promote --scan` with the key (section 6, Promote), and commits whichever of `weights/`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md`, `RESULTS.md`, `reads.jsonl` and `tries.jsonl` changed back to the branch. It commits after a failed `promote` too, and after a scan that repaired or reset the files (exit 3), since those files are then safe to commit, so a read that failed its gate is still counted; the job then fails with the scan's exit code. After any other nonzero scan code it commits nothing and fails with that code. The promoted weights are the ones CI trained from the committed code. Every shell step runs under `set -euo pipefail`. A package inside a larger repository moves the file to the repository's `.github/workflows/` and sets the working directory.

Level 3 assumes the eval file and the code it imports were reviewed before the workflow runs: that code runs in the CI job with the decrypted rows in memory. The mute and the scan of the committed files catch the ways it could print or commit a test input by accident, not every way a hostile change could send one elsewhere. The key is the guarantee; `CI=true` is a convention anyone can set. Anyone who can read the key file can decrypt the test set, so the key goes into the CI secret store (`gh secret set GPU_ENGINE_TEST_KEY < <key path>`) and the file is deleted from any machine an agent works on. A lost key loses the test set: keep a copy where no agent can read it. `docs/sealed-test-set.md` is the walkthrough.

The rules these checks enforce are the invariants in section 8.

## 8. The sealed test set (invariants)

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

What level 2 covers and what it does not. `promote` mutes the package's output from the counted read until it returns, output deferred to a microtask, `process.nextTick` or a zero-delay timer included, and the `gpu-engine` process stays muted until it exits (section 6, Promote). Outside level 2, when `promote` runs through the API (`runPromote`) in a process that keeps running: output the package's code schedules with a longer delay, and references it saved when the process loaded it before `promote` did. Outside level 2 everywhere: writes through a file, a socket or a file descriptor the package's code opens itself (the files the promote workflow commits are scanned for test inputs, section 6, Promote, step 8), and stream methods called on `process.stdout` or `process.stderr` from their prototypes rather than the instance. Level 3 is the guarantee against both: the rows are decrypted only in memory, in the CI job, which runs the committed code and nothing else. Level 3 assumes that code was reviewed (section 7, Level 3).

Why: an agent that iterates against a check will fit it, so a test set it can see stops measuring anything. One leaked list of test failures is enough to tune against, so every path to the test set is closed, not most of them.

## 9. Runtime

```ts
const model = await loadModel(weights, { backend: 'auto' }) // 'auto' | 'webgpu' | 'cpu'
const [error, out] = await model.run(input)
model.inspect() // { backend, reason, bytes, macs, inputMax?, head? }
await model.destroy() // frees the GPU buffers, and the device if the model opened it
```

- Results are `[error, data]`. `run` never throws.
- `availability({ definition })` reports which backend `auto` would run a model of that definition on, before anything loads, in the spirit of the [Chrome Decisions API explainer](https://github.com/explainers-by-googlers/decisions-api).
- `inspect()` names the backend that ran and why, the weight bytes, the multiply-adds and the token limit.
- Browser first: WebGPU is the main path.
- `auto` MAY pick the CPU for inputs too small to pay for a GPU round trip. The threshold is measured, not assumed.
- The same weights file MUST run on every backend.
- The CPU forward pass MUST be the trainer's forward pass, the same code.

### Loading and running

- `loadModel(weights, { backend, definition?, gpu?, device?, table? })` never rejects. `weights` is a `Uint8Array` or an `ArrayBuffer`; anything else is `WEIGHTS_FORMAT_INVALID`. The file carries its definition, so nothing else is needed to run it. A file the reader rejects returns `WEIGHTS_FORMAT_INVALID`, `WEIGHTS_VERSION_UNSUPPORTED` or `WEIGHTS_DEFINITION_MISMATCH`.
- `definition` types the result: a tag head's labels type the tags, a pooled class head's labels type the class. Its hash MUST equal the hash in the file, else `WEIGHTS_DEFINITION_MISMATCH`. Budgets are not part of the hash.
- `gpu` is a WebGPU entry point: `navigator.gpu`, or `create([])` from the `webgpu` package in Node. The public types declare it as `GpuEntryPoint`, a structural interface with only `requestAdapter`, so the declarations of `gpu-engine` name no WebGPU or DOM type, and a project compiled with `lib: ["es2023"]`, no `@webgpu/types` and `skipLibCheck: false` typechecks against them.
- `device` is a `GPUDevice` the caller opened, so the model shares it with the rest of the app, such as another WebGPU library that renders from the same queue. The public types declare it as `GpuDevice`, a structural interface with only `queue` and `lost`, for the same reason as `GpuEntryPoint`. With `device` the runtime never calls `requestAdapter` and ignores `gpu` and `navigator.gpu`; it names the adapter from `device.adapterInfo`. A value missing a `queue` object, a `lost` promise or any of the `createBuffer`, `createShaderModule`, `pushErrorScope` and `popErrorScope` methods is not a device: `webgpu` returns `RUN_BACKEND_UNAVAILABLE` naming it, and `auto` runs on the CPU by rule 1. The model never destroys a device it did not open, also when it fails to start on it. If loss is already known when setup finishes, startup fails; if loss happens after startup, WebGPU runs return `RUN_GPU_FAILED`.
- Every error `run` returns, and every load error, has a run code: `WEIGHTS_FORMAT_INVALID`, `WEIGHTS_VERSION_UNSUPPORTED`, `WEIGHTS_DEFINITION_MISMATCH` or a `RUN_*` code. `RunError['code']` is that union, `RunCode`. A weights file whose own definition fails a definition check (`DEFINE_*`) does not load and returns `WEIGHTS_FORMAT_INVALID`; any other code thrown inside a run becomes `RUN_FAILED`, its message starting with the original code.
- There is no default backend. A missing or unknown `backend` is `RUN_BACKEND_UNAVAILABLE`.
- A model that failed to load still resolves. Every `run` returns the load error, and `inspect()` names it in `reason`.
- `run(input)` returns `[error, undefined]` or `[undefined, data]` and never throws. An input that is not a string or a `{ text, flags }` object, an undeclared flag, or a flag list without one boolean per token is `RUN_INPUT_INVALID`. Empty text runs and gives an empty result. Text longer than `input.max` tokens runs on its first `max` tokens; the tokens after them get no output. When a logit (a retrieve head: a score) is not finite, the head would decode it to a label chosen by accident or to `Infinity`, so `run` returns `RUN_OUTPUT_NONFINITE` instead of decoding. Any other failure inside the backend is `RUN_FAILED`.
- `inspect()` returns `{ backend, reason, bytes, macs, inputMax?, head? }`: the backend that runs, the rule that chose it, the byte length of the weights file, the multiply-adds per token from the plan (`macsPerToken`), the loaded definition's token limit (`input.max`) and its head kind (`tag`, `pooled` or `retrieve`). `inputMax` and `head` are absent if loading failed.
- A package that `gpu-engine build` wrote for a `tag` or `pooled` definition has no code for a retrieve head (section 6, Build). Weights with a retrieve head passed to its `loadModel` do not load, and every `run` returns `RUN_HEAD_MISSING`, on every backend and before the table is checked. `loadModel` imported from `gpu-engine` itself runs every head.
- A `retrieve` model needs `table`: a non-empty array of `{ id, text }` rows, each `id` a non-empty string no other row uses and each `text` a string. Without it, or with a row that breaks this, the model does not load and every `run` returns `RUN_TABLE_MISSING`, naming the row. At load the CPU encodes every row with the one forward pass, or takes the vector of a row with the same text from a live model (Rows shared between models), so the row vectors are bitwise those the harness scored on dev, and the WebGPU backend uploads them after the weights. The encode is sliced (below). `run(input)` returns the ranking: one `{ id, score }` per table row, the highest score first, table order on a tie. The table types `id`: a table written inline or `as const` gives the union of its ids, any other table `string`. `runLogits` returns the scores in table order. Other heads ignore `table`.
- `loadModel` encodes the table in slices of about 5 ms and yields a task between two slices, so a page, a worker or a server keeps answering while a large table loads. The clock is read between rows, every 256 UTF-16 units of text or more, so a slice overruns by at most the rows of one such stretch, and an encode that fits one slice never yields. Slicing changes no vector bit, ranking or error. `loadModel` reads the weights, the options and every row before the first yield, so a caller MAY change them once the call has returned its promise. Loads MAY overlap (Rows shared between models). The device opens after the encode, and a caller's device lost during the encode fails the start like one lost before it. The yield is one `MessageChannel` message on a new channel, closed on delivery or when the send fails: browsers do not clamp or throttle it as they do timers, and it leaves nothing that keeps a Node process alive. Where `MessageChannel` or `performance` is missing, a `MessageChannel` throws, or the clock stands still during CPU work as on some edge runtimes, the encode runs in one stretch. The weights decode, the table check, the search for rows to share and the harness's own encode stay synchronous.
- `run(input, { limit })` on a `retrieve` model returns exactly the first `limit` entries of the ranking `run(input)` returns, on both backends. A `limit` above the row count returns every row. `limit` is a positive integer: any other value (`0`, a fraction, `NaN`, `Infinity`, a string, `null`), or one that throws when read, is `RUN_INPUT_INVALID`, and so is any `limit` on a `tag` or `pooled` model, whose output has no ranking to cut. It is returned as every run error is: no second argument makes `run` throw or reject. The check comes after the load error and `RUN_MODEL_DESTROYED` and before the input is read. Without a `limit`, or with `limit: undefined`, nothing changes. A second argument that is not an object is ignored, so `inputs.map(model.run)`, which passes an index there, still ranks every row. Every row is still scored and checked: a score that is not finite is `RUN_OUTPUT_NONFINITE` also when its row would not be returned. On a table of 64 rows or more a limited run MUST NOT create an object per table row. The selection runs on the CPU.
- `availability({ definition, gpu?, device? })` returns the `{ backend, reason }` that `auto` would choose for a model of that definition, without loading weights or opening a device (Backend rules).
- Runs on one model MAY overlap. Each returns the result it returns when the runs go one at a time; on WebGPU each result is bitwise equal to the result of the same run alone, and the runs are submitted in call order, several in one submit where that saves time (WebGPU pipeline). A run that fails returns its own error and changes no other run. Each run makes its own `auto` choice, and `inspect()` reports the choice of the latest run started (a run that waits for WebGPU to open has no choice until then, and a run started after it keeps its place as the latest).
- `destroy()` frees the model's WebGPU buffers once the runs already called have finished, destroys the device when the model opened it, and resolves then. A device passed as `device` stays open for its owner. It never rejects, and calling it again does nothing more. Every `run` called after it returns `RUN_MODEL_DESTROYED`. On the CPU it frees the reusable buffers and what the model kept of its previous run, ends the model's runs and lets go of the texts of a `retrieve` table.

### Runs that repeat

An app often runs a text that is almost the one before it: an editor on each keystroke, a streamed text that grows, the same input again. On the CPU, `run` then recomputes only what the change reaches. Nothing in the API shows it: every output and error is bitwise the one a newly loaded model gives.

- A CPU-only retrieve model may reuse the last bounded ranking for the identical string and limit. Each caller gets a fresh array and fresh matches. Object inputs are always read again. Destroying the model drops the ranking and query.
- A model keeps one previous run: its feature rows and the output of every op. Only the CPU runs of `run` with at least `REUSE_MIN_MACS` multiply-adds (`macsPerToken * tokens`) read or replace it, `auto` models included. A smaller run costs too little to gain, so it leaves the previous run as it is. `runLogits`, the harness and the trainer always make the whole pass.
- The changed tokens are the ones between the longest start and the longest end that the feature rows of both runs share. The end may have moved, when tokens were added or removed. With only embed and dense layers, an insertion can also shift the end one token right while the last token falls out of the window. When the counts match and the ends differ, the CPU compares the new end with the previous end minus its last token. Only whole matching feature rows move, flags included.
- `embed`, `dense` and `tag` recompute the changed tokens. `conv` recomputes every token whose window holds a changed token or crosses the place of a removal, and passes that wider span on. `biScan` starts each direction at the first changed token it meets, from the kept state before it, and past the changed tokens stops where the new state has the bits of the kept one; a state that never does is recomputed to the end. `pooled` and `retrieve` heads add up every token in order, as in any run, since a float sum depends on its order.
- It is the same forward pass: `forward` passes each op the span of tokens to compute, and the span is every token in an ordinary pass. No op has a second copy of its arithmetic.
- The outputs are kept from the first run that shares at least half of its tokens with the one before it. Until then a model keeps the feature rows only, so a list of unlike inputs costs a comparison and a copy of the rows.
- A previous run allocates nothing at load, and nothing for `backend: 'webgpu'` or for a model whose longest run stays below `REUSE_MIN_MACS`. Its feature rows grow on demand up to `room` tokens (`4 * slots` bytes per token), and once its outputs are kept each per-token op grows on demand up to `room` tokens (`4 * outWidth` bytes per token) while a `pooled` or `retrieve` head keeps one row (`4 * outWidth` bytes). `room` is `input.max`, or as many tokens as fit alongside the fixed head row in `REUSE_MAX_BYTES` (32 MiB) when that is fewer. So the size of a run decides, not `input.max`: a run of more tokens than `room` makes the whole pass and, like a small run, leaves the previous run as it is. `destroy()` frees the kept buffers and the CPU scratch buffers.
- `run` finishes a CPU run before it returns its promise, or in one stretch after the wait when it waited for WebGPU to open (Backend rules), so overlapping calls do not share a half-updated previous run. A run that throws inside the pass leaves none.

`REUSE_MIN_MACS` is 50000, above the longest run of every model shipped here: below it a whole run took under 0.06 ms (Apple M4, Node 24), and those models never reuse one. It and `REUSE_MAX_BYTES` are in `src/runtime/cpu.ts`.

### Rows shared between models

A row vector depends only on the definition, the weights and the row's text. So a load MAY take the vector of a row from a live model instead of encoding it again: the same table fetched again, a table with some rows changed, several components that load one model, or a load after a lost device. No API turns this on or off, and only the load time and the memory show it: vectors, scores, ranking, tie order and errors are those of a load that encoded every row.

- Two models share rows only when their definitions have the same canonical JSON and every weight, as decoded, has the same bits. The definition hash only skips a comparison; it never proves equality. A model with more than 1000 weights per table row shares nothing, since comparing its weights could take longer than encoding the table. A row is taken only when its whole text is equal. Ids do not matter and are never shared.
- The table is checked before anything is looked up, so a bad table reports the same error.
- A load takes rows from one live table: of the newest 64 live tables, the one with an equal definition and weights that agrees with the new table on the most of up to 16 sampled rows. Ties favor a table whose texts all match in order, then the newest table. A row is looked for at its own position counted from the start and from the end, which covers a row changed, inserted or removed in place. The rows still missing are looked up by text only when the live table has at most twice as many rows as are missing and holds at least one of up to 16 sampled missing texts, so the search stays small next to the encoding it can save.
- A table whose texts all equal the live one's, in the same order, uses the same vectors array, texts array and weights array. Nothing writes to them after load, and no API hands them out. Any other table that shares rows uses the same weights array and gets a vectors array of its own. Each WebGPU model still uploads its own buffers. A load that uses a live table whole makes it the newest again.
- If the tables have equal length and fewer than half the rows differ, each differing row is also checked against its two neighbors and the first and last differing positions in the live table, so moving one row reuses the shifted rows.
- A load can take rows from a table only once every row of it is encoded.
- Loads that overlap share the encode, not its promise. A load joins a running encode when the definition and weights are equal, at least half of the sampled rows have an equal text, and the running table has at most twice as many rows. It then runs slices of that encode itself until every row is encoded, and looks for rows as above. So models loaded together encode their table once. A load MUST NOT await anything another load has to resolve: when a load is abandoned between two slices, as a cancelled request on an edge runtime, the others finish the encode. A load runs a slice only when no other load ran one since it last yielded, so any number of loads run one slice between two yields, not one each. If a shared encode throws, the load that started it fails, and the others look again and encode their rows themselves. The runtime finds a running encode through a weak reference, so one that no load drives is either finished by a later matching load or collected.
- The rows of a live table stay valid for a load that took them, also when their model is destroyed or dropped during that load.
- The runtime finds live tables through weak references only, and each load of a `retrieve` model removes the dead ones. A model whose rows a later load can take keeps the texts of its table and its weights until `destroy()`, or until the app drops the model. A model that shares nothing keeps no texts. After `destroy()` a later load may or may not still find them.

### Backend rules

A WebGPU device is the `device` option. Without it, a WebGPU entry point is the `gpu` option, else `navigator.gpu`. In Node, `gpu` is the `webgpu` package's `create([])`, which the caller keeps referenced while the model lives. Nothing in the runtime touches a WebGPU global at import time.

| Request  | Backend                                                                          | Reason names                                          |
| -------- | -------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `cpu`    | CPU                                                                              | the request                                           |
| `webgpu` | WebGPU; `RUN_BACKEND_UNAVAILABLE` without a device, an entry point or an adapter | the request and the adapter, or why it is unavailable |
| `auto`   | CPU or WebGPU by the first rule that applies, in the order below                 | the rule and its numbers                              |

For `auto`, `scoreMacs` is the number of retrieve table rows times the vector size, counted once per run even with a ranking limit. It is zero for other heads. `availability` has only the definition and uses zero, so a loaded retrieve model can choose WebGPU even when the definition alone predicts CPU. The per-token count in `inspect()` excludes scoring.

`auto` rules, in order:

1. No WebGPU device and no entry point: CPU.
2. `macsPerToken * input.max + scoreMacs < AUTO_WEBGPU_HARDWARE_MIN_MACS`, the lowest threshold: CPU, without requesting an adapter or loading the WebGPU code, since no run of this model can reach any threshold.
3. The entry point finds no adapter: CPU (`no WebGPU adapter`). A `device` skips this rule.
4. The adapter, or the adapter the `device` came from, sets the threshold: `AUTO_WEBGPU_HARDWARE_MIN_MACS` for a hardware adapter, `AUTO_WEBGPU_MIN_MACS` for any other. `macsPerToken * input.max + scoreMacs` below it: CPU, without opening a device or loading the WebGPU code. The reason names the adapter.
5. The WebGPU code does not load, or the device or a pipeline fails to start: CPU (`WebGPU failed to start`).
6. Otherwise the model opens WebGPU and picks per run: the CPU when `macsPerToken * tokens + scoreMacs` is below the threshold of rule 4, WebGPU from there. `inspect()` reports the latest run's choice and its numbers.
7. The device cannot make the buffers for a run of that length: CPU for that run (`no WebGPU buffers for this length`), with the result the CPU gives. The failure becomes known during the run, and later runs of a length that needs those buffers use the CPU without trying again, whether they overlap or not. Shorter runs keep their rule 6 choice (WebGPU pipeline, Buffer sizes).

`loadModel` applies rules 1 and 2 at load. With a `device` it applies the others at load too. With an entry point it leaves them to the first run that needs them, since requesting an adapter, opening a device and compiling cost far more than a short run, and an app may only make short ones:

- A run with `macsPerToken * tokens + scoreMacs` below `AUTO_WEBGPU_HARDWARE_MIN_MACS`, the lowest threshold, is a CPU run on every adapter. It requests no adapter, opens nothing and never waits.
- The first run at or above it requests the adapter and applies rules 3 to 6. It waits for the outcome and then runs on the backend the rules give it. It MUST NOT run on the CPU to save the wait: the backend of a run depends only on the adapter, the model, its table and the token count, unless rule 7 applies, so the same input gives the same bits each time.
- Runs at or above it that start in the meantime wait for the same opening and then run in call order. A model requests one adapter and opens at most one device, whatever the outcome: when rule 3, 4 or 5 applies the model stays on the CPU, with that rule as its reason, and no later run tries again.
- `destroy()` during the opening waits for it, lets the runs already called finish, and then frees the buffers and the device.
- An adapter or a device request that never settles leaves the runs that wait for it, and `destroy()`, pending. The load and the shorter runs do not depend on it.
- Until the opening settles, `inspect()` answers the CPU for a model that has had no shorter run, with a reason that says WebGPU is not open yet and names the lowest threshold. It does not name an adapter, since none was requested. `availability` does request one, so it MAY answer WebGPU for the same model.

An adapter is a hardware adapter when `info.isFallbackAdapter` is not `true` (WebGPU's `GPUAdapterInfo` has it; some browsers leave it out) and its name is known and is not a software rasterizer's (section 10). An `unnamed adapter`, or one whose `info` cannot be read, may be anything, so it takes the higher threshold.

`AUTO_WEBGPU_MIN_MACS` lives in `src/runtime/auto.ts` and is 51314688, measured by `scripts/bench-threshold.ts` and recorded in `docs/measurements/auto-threshold.json` (adapter, CPU, date, Node version, load average before, after each sweep and at the end, the table and the chosen value), which a test keeps equal to the constant. The script runs one fixed sweep (tag models of widths 8 to 256, inputs of 1 to 256 tokens) on both backends through `loadModel`, with Dawn (the `webgpu` package) as the entry point, and takes the median of warm runs per cell. It runs the whole sweep five times in a row, and each cell takes the median of its five sweep medians, so one burst of load from other jobs does not move a cell. The threshold is the smallest multiply-add count from which WebGPU beats the CPU in every measured cell; if the CPU won at the largest count, the threshold would be the largest count measured. It was measured on a software adapter (llvmpipe) on a shared 4-core VM under load from other jobs (load average 2.5 to 4.2 during the run), so it is noisy: the recorded run chose the largest count measured. WebGPU was faster in 6 cells below it, from 258048 multiply-adds up, but the CPU won the cell of width 128 at 256 tokens (13074432 multiply-adds, 23.9 ms against 26.9 ms), and the rule waits until every larger cell agrees. Earlier single-sweep runs of the same sweep chose 51314688, 12828672 and 13074432. On that machine `auto` therefore runs almost every input on the CPU.

`AUTO_WEBGPU_HARDWARE_MIN_MACS`, in the same file, is 12828672: 15.1 times the crossover of the same script and sweep on one GPU (apple metal-3, Apple M4), 847872, recorded in `docs/measurements/auto-threshold-hardware.json` with the crossover and the margin. A test keeps it equal to the constant and at least 4 times the crossover. On a hardware adapter a cell counts as won only when WebGPU won each of its five sweeps; three more runs of the sweep gave 801792, 817152 and 801792. An earlier runtime on a busier machine gave 3207168, and the constant was set to four times that. The lower crossover does not lower the constant: it says that this GPU and its shaders got faster, not that other GPUs did, so it widens the margin, which is there because one GPU stands for all of them. The texts of two runs in a row differ in every token, since the CPU would otherwise reuse the run before (Runs that repeat) and the table would time that instead of a whole pass. A CPU run grows with the multiply-adds, while a WebGPU run near the crossover is mostly fixed cost, so at the threshold WebGPU was 4.9 to 16.6 times faster than the CPU, and a GPU up to 4.9 times slower next to the same CPU would still break even there (modelled from the table, not measured; one 8 times slower would run up to 1.6 times the CPU's time). Between the crossover and the threshold `auto` stays on the CPU, where this GPU would win by 1.7 to 3.8 times. Real browser: not run. The threshold compares warm runs only. Opening the device and compiling the pipelines, which the first run at or above the lowest threshold waits for, cost 7 to 10 ms with cached shaders and 94 to 659 ms with new ones (3.2 s was the worst load seen on the busy machine), which a model at the threshold earns back after up to about 120 full-length runs (about 570 for the worst load), so an app that runs a model once on a long input SHOULD ask for `cpu`.

`auto` does not time a model's runs to correct its choice. The choice depends only on the adapter, the model, its table and the token count, so the same model gives the same bits for the same input on one machine. Timing would need runs on the CPU at full length, which block the thread, and would make the backend, and so the last bits of a result, depend on what else the machine was doing. An app for GPUs that are weak next to their CPU SHOULD time `cpu` and `webgpu` itself and ask for the faster one.

`availability({ definition, gpu?, device? })` applies rules 1 to 4 to the definition's plan; with a `device` it requests no adapter and names the rule `WebGPU device given`. For every model trained here rule 2 applies, so it answers the CPU, as `auto` runs it, and requests no adapter. When none applies it answers WebGPU, and its reason says that `auto` picks per run and names the token count from which a run reaches the threshold of that adapter. When there is an entry point, a missing definition or one that cannot be planned answers the CPU with its code in the reason; it never throws.

### WebGPU pipeline

- The CPU featurizes the input (the one featurizer) and uploads the feature rows. Every op of the plan runs its WGSL passes (`wgsl(op, io)`, section 5) in one command encoder, op `k` reading op `k - 1`'s output from one of two ping-pong scratch buffers sized for the length of the run (Buffer sizes, below). One readback returns the logits, and maps only the bytes the run wrote, not the whole readback buffer; the head decodes them on the CPU, as on the CPU backend.
- The pipeline asks the op registries for each planned op's template and names no op itself, so a layer or head that ships a `wgsl` template runs on WebGPU without changes to the runtime.
- Dispatch size. A dispatch takes at most 65535 workgroups per dimension by default, 4194240 invocations of the 64 each 1D workgroup has (or 524280 channels for the 2D `@workgroup_size(8, 32)` pool and scan passes). An input whose tokens times the width of an op pass that, a table with more rows and a wider head are all valid, so every pass MUST number its invocations or channel groups over x and y and continue in y when x is full, and take the run of a batch from z. Below the limit y is 1.
- Weights upload once when WebGPU opens (at load, or at the first run that needs it, Backend rules), as the same dequantized float32 array the CPU uses. Pipelines compile then with `createComputePipelineAsync`, all started together, so a load does not block the event loop while the driver compiles. A device without that method compiles with `createComputePipeline`, and a validation failure reads the same. When several passes fail to compile, the first in plan order is the error the load reports, with its pass label. An exception thrown while the passes are being set up is reported as it is, before any compile error. A device lost while its pipelines compile fails the load as soon as the loss is known, with the loss as the error, and does not wait for the compiles: the load frees its buffers, destroys the device when the model opened it, and ignores how the compiles end.
- WebGPU code whose chunk does not load, a device or pipeline that fails at load, a validation error during a run, and a lost device are `RUN_GPU_FAILED`. After a device is lost every run on WebGPU returns `RUN_GPU_FAILED` (an `auto` run below the threshold still runs on the CPU); nothing throws. This covers every `auto` model that opened a device: on a hardware adapter, one that had a run of 12828672 multiply-adds or more, a quarter of the 51314688 a software adapter needs. A caller that keeps such a model for long SHOULD load it again after `RUN_GPU_FAILED`.
- Buffer sizes. A run alone uses the smallest set of input, scratch, temp and readback buffers that holds its tokens, so a short run of a model with a large `input.max` does not pay for the longest input.
  - Device limits. When the runtime opens a device from an adapter and the largest buffer the model needs (weights and table vectors together, or any buffer of the longest run) exceeds WebGPU's default `maxStorageBufferBindingSize` (128 MiB) or `maxBufferSize` (256 MiB), it requests the needed limit in `requiredLimits`, clamped to `adapter.limits`, only for limits the adapter raises above the default. When the defaults suffice or the adapter exposes no higher limits, it calls `requestDevice()` with no arguments.
  - The capacities are `input.max` and, from there down, an eighth of the one before, rounded up, until one is 512 tokens or fewer: 65535, 8192, 1024 and 128. A model whose `input.max` is 512 or less has one set. A `retrieve` model has no capacity whose scratch buffer would hold fewer floats than the table has rows, since that buffer could not shrink. A scratch or temp buffer holds `capacity * maxWidth` floats, or one per table row when that is more. All sets together take about a seventh more than the largest.
  - The load makes the smallest set, its first readback buffer included, so a device that cannot make it fails the load. The first run that needs another one makes it, inside its own error scopes. A set is never resized, and `destroy()` frees it, so making one touches no buffer that another run uses.
  - The load checks the buffers for `input.max` against the limits of the device. When one exceeds `maxBufferSize` or `maxStorageBufferBindingSize`, or the device names no limits, the model has only the set for `input.max` and the load makes it. A device that refuses that set fails the load with `RUN_GPU_FAILED` and its own error.
  - A set that cannot be made, because memory runs out or the device refuses a buffer, fails the run that makes it, and every run that used the set before the failure was known. Its first readback buffer counts as part of it. The set is freed, and the model never tries it again, nor a larger set it has not made yet: one failed allocation per length is the most a model pays. Later runs of a length whose set was given up fail with the same error and no GPU work, also when a larger set exists. Lengths that need a set the model has keep running on it. `webgpu` returns that failure as `RUN_GPU_FAILED`; `auto` runs the input on the CPU instead (Backend rules, rule 7). Runs that fit another set are not affected.
  - A run joins a batch only when the set for its length is made. So a run that has no set alone has none in a batch either, and runs called before the failure was known get the same outcome as the ones after it.
  - When a readback buffer for one more overlapping run cannot be made, that run goes again and the model keeps to one submit in flight from then on, so each run has the first readback buffer of its set, as it has alone. If a run in flight on its own finds that buffer gone (a run that failed freed it) and cannot replace it, the set is given up as above.
  - Only making buffers counts. A validation error in the passes of a run and a lost device are `RUN_GPU_FAILED` on `auto` too.
- Overlapping runs share the params buffer, and the input and scratch buffers of their set. The rest of this item is about a run that goes alone; a batch, below, has buffers of its own. Each such run has a readback buffer of its own. It writes its input, encodes its passes and the copy to its readback buffer, and submits, in one synchronous step. The WebGPU queue executes writes and submits in the order they are issued, so a run reads its own input and its output is copied before the next run overwrites it. At most 16 submits of a model (`MAX_RUNS_IN_FLIGHT` in `src/runtime/program.ts`), each one run or one batch, are not yet read back; later runs wait, in call order. A program also caps the total multiply-adds in flight across queued submits (`MAX_IN_FLIGHT_MACS` in `src/runtime/program.ts`, 150000000), so bursts of long runs or large retrieve tables do not starve other work sharing the GPU or over-allocate readback buffers, while always allowing at least one submit in flight. Readback buffers are reused and freed by `destroy()`, so overlapping adds at most 15 readback buffers per set to the one a single run needs. A readback buffer holds the most floats a run of its set can return, not a scratch buffer: `capacity * outWidth` for a tag head, `outWidth` for a pooled head and one score per table row for a retrieve head, rounded up to a multiple of 16 bytes and at least 16. A run that asks for more fails before it submits. On a lost device, runs in flight and runs that wait all return `RUN_GPU_FAILED`.
- Runs that overlap MAY share a submit and a readback, a batch (`src/runtime/batch.ts`). Results, errors and call order stay those of the runs alone.
  - The first run of a tick is submitted in its call. The ones called after it in the same tick wait for the end of the tick (a microtask) and are then taken from the front of the queue, as many as fit.
  - A batch groups its runs by exact token count, so nothing is padded, and each pass covers a group in one dispatch. There is one module and one pipeline per pass: a run alone is a dispatch of one run. No float operation depends on how many runs share the dispatch or on their place in it, only the addresses do, so a run computes the same values in a batch and alone. WebGPU does not promise that one pipeline rounds alike in every invocation; the bitwise guarantee rests on that, as it does for the same run submitted twice.
  - A batch holds at most 65536 floats per activation, 16384 floats of logits and 64 distinct token counts. A run of 0 tokens, and one that no second run fits next to, go alone: with a table of more than 8192 rows every run does. A batch takes one of the 16 places.
  - The first batch allocates the batch buffers, so a model whose runs never overlap holds none. They are sized for the tokens, the floats of logits and the distinct token counts of that batch, each rounded up to a power of two. A batch that needs more replaces them with larger ones, also while earlier batches are in flight, and they never shrink. At the limits above they hold about 1.2 MiB plus the input rows, and each batch in flight adds a readback buffer of at most 80 KiB. `destroy()` frees them.
  - A batch that fails for any reason changes no run's result: its runs go again, one by one, and each reports what it reports alone. The program then stops batching for good, and frees the readback buffer of the batch at once without waiting for its map.
- A run that fails frees its readback buffer, whether allocation, validation, mapping or the copy failed. The model scopes validation, out-of-memory and internal errors at load and during runs, including the call to map the readback buffer. It pops every scope it pushes before it awaits anything, so code sharing the device gets its own errors and the model gets its own. A throw before the submit is the error the run reports. Otherwise a scope failure cancels any pending readback without waiting for it, and out-of-memory takes precedence over validation from an invalid buffer. The adapter is named by `adapter.info` (vendor, architecture, description), and `unnamed adapter` when the adapter has no `info`, as in browsers that leave it out.
- WebGPU logits MUST match the CPU logits within the model's parity tolerance and decode the same. The test suite checks a whole tag model on 50 inputs within 1e-3, a whole pooled model of each form (class labels, and values compared number by number) on 20 inputs within 1e-3, 24 and 100 concurrent runs against the same runs one at a time, bitwise, and a whole retrieve model's scores against 100 rows on 30 inputs within 1e-3 with the same top score, on a software adapter (llvmpipe); real GPU: not run, real browser: not run.
- A `retrieve` model's pipeline appends the score step after the tower, with the row vectors uploaded after the weights in binding 0 without concatenating them on the CPU, and reads back one score per row. The upload writes the table in consecutive chunks of at most 4 MiB from the original array, including any final partial chunk, before the first dispatch.
- With backend `webgpu` every run is on the device, so after the upload the model keeps no copy of its decoded weights in JavaScript memory, unless a later load can take its table rows (Rows shared between models). `auto` keeps them for the runs on the CPU.

## 10. Parity

Trainer equals CPU equals WGSL, within a stated tolerance, on fixtures.

| Pair                           | Tolerance                                                                        | Where it runs                                                                                            |
| ------------------------------ | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Trainer and CPU                | Identical: they share the forward pass                                           | CI                                                                                                       |
| CPU and WGSL, software adapter | Same decoded result on every fixture, logits within a tolerance stated per model | CI, on Dawn (the `webgpu` package) over lavapipe                                                         |
| CPU and WGSL, real GPU         | Same as above                                                                    | Locally, reported in the model card                                                                      |
| CPU and WGSL, real browser     | Same as above                                                                    | Not run by `gpu-engine parity`, which runs in Node; `examples/browser-demo` runs it by hand (section 12) |

For each comparison, parity requests a fresh adapter, passes that adapter to the runtime to open the device, and uses its name to label the result. If the request throws or returns no adapter, parity reports `PARITY_ADAPTER_MISSING`.

For a `retrieve` model the compared logits are its scores against the table, so the parity fixtures need the package's table, and the trainer side is the forward pass followed by the score step.

`gpu-engine parity` runs in the model package. It loads the promoted weights, `weights/<name>.bin`, which MUST have the SHA-256 that `report.json` records (`VERIFY_WEIGHTS_CHANGED`; no `report.json` is `VERIFY_REPORT_INVALID`). Its fixtures are every dev input, in file and line order, and four built-in edge inputs: empty text, one token, exactly `input.max` tokens and `input.max + 3` tokens. It never reads the test set: the dev files go through the one module that opens data files, and it takes no digest.

1. Trainer and CPU: the forward pass (section 5) on the weights the harness decodes, against `loadModel(weights, { backend: 'cpu' })`. The logits MUST be bitwise identical.
2. CPU and WGSL: `loadModel(weights, { backend: 'webgpu', gpu })`, where `gpu` comes from the `webgpu` package, resolved from the model package folder (a devDependency there) and imported only when parity runs. When it does not resolve, does not load or finds no adapter, parity fails with `PARITY_ADAPTER_MISSING`, whose fix names the install with npm (`npm install --save-dev webgpu@^0.6.2`), the package manager a scaffolded package uses. Parity names its adapter by vendor, architecture and description, and an adapter without `info`, which some browsers leave out, is `unnamed adapter`. It destroys both models it loads, on a pass and on a failure, so no GPU device outlives the command. On every fixture both backends MUST decode to the same result (`PARITY_DECODE_DIFFERS`), and the largest absolute logit difference over all fixtures MUST be within `eval.parity.tolerance` (`PARITY_TOLERANCE_EXCEEDED`). The decoded result is `eval.decode(output, input)`, or the head output when the eval has no decode. It is compared value by value, and the numbers in it (a values head, retrieve scores) within the tolerance: a number matches a number within the tolerance when both are finite, so a non-finite number never matches; an array matches an array of the same length position by position, a hole read as `undefined`; a typed array matches a typed array of the same type and length element by element; a plain object (its prototype `null` or an `Object.prototype`, from any realm) matches a plain object with the same own enumerable string and symbol keys, compared key by key. Any other value (a string, a `Date`, a `Map`, a `Set`, a class instance) matches only a value that Node's `util.isDeepStrictEqual` finds equal to it, numbers inside it included, so a `Set` of numbers is compared exactly and two objects of different kinds never match, even when neither has enumerable keys. The comparison is symmetric: swapping the CPU and WGSL results never changes it.
3. A non-finite logit on either backend, and any trainer and CPU difference, also fail with `PARITY_TOLERANCE_EXCEEDED`.

Array and typed array subclasses use deep strict equality, not element-wise tolerance. When comparing decoded ordinary arrays and plain objects, a cycle must point back to corresponding ancestors on both sides. Sharing an object outside a cycle does not affect the comparison.

The adapter is a software adapter when its name matches a software rasterizer (llvmpipe, lavapipe, SwiftShader, softpipe, WARP, or the word `software`); `MODEL_CARD.md` and parity share that one classification with the `auto` threshold (`softwareAdapter` in `src/runtime/adapter.ts`). On a software adapter parity prints `real GPU: not run` and names the software adapter. On any other adapter the CPU and WGSL result is a real GPU result: parity prints it as the real GPU line and records it in `realGpu` as `<adapter>: largest logit difference <d> (tolerance <t>), decoded results differ on <k> of <n> fixtures`.

On a pass it writes `parity.json` (date, weights SHA-256, adapter name, tolerance, fixture count, `trainerCpu: "identical"`, the largest difference, the number of decode differences, `realGpu` (`"not run"` on a software adapter, else the result above)) and regenerates `MODEL_CARD.md` from `report.json` and that file. Parity runs in Node, never in a browser, so nothing it writes records a browser run: the model card always states `Real browser: not run`. A `parity.json` written before this rule has a `realBrowser` field; it still reads, the field is ignored, and when only the date or that field would change the file keeps its bytes, so a second run changes no committed file. On a failure it prints every diagnostic, writes nothing and exits 1. The CI `gpu` job builds the package and runs `gpu-engine parity` in every `examples/*` folder that has a `report.json`; with none, the step passes.

Each layer and head is also checked on its own: its WGSL output equals its CPU forward pass within 1e-5 on random inputs for 1, 2 and the maximum number of tokens (`pnpm test:gpu`), `biScan` also at output widths up to 256, and the `retrieve` score step equals its CPU scores within 1e-5. That run fails, rather than skips, when no adapter is found.

## 11. API

This is the API as built. The reference for each part is in `docs/`: `docs/runtime.md` (`loadModel`, `run`, `inspect`, `destroy`, `availability`), `docs/harness.md` (the model package and every command), `docs/cli.md` (every command and flag), `docs/layers.md` (the catalog), `docs/data.md` (bringing your own rows), `docs/apps.md` (using a built model package in an app), `docs/weights-format.md` and `docs/diagnostics.md`. `llms.txt` indexes them.

The package has two entry points:

| Entry                | Where it runs   | What it holds                                                                                                                                                                                                                                                                                                           |
| -------------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu-engine`         | Browser or Node | `defineModel`, `defineEval`, `defineDataset`, the builders, `tokenize`, `loadModel`, `availability`, `GpuEngineError`, and the types a model file, an eval file and an app use (below)                                                                                                                                  |
| `gpu-engine/harness` | Node only       | The commands (`runNew`, `runLoop`, `runPromote`, `runParity`, `runInspect`, `runDoctor`, `runBuild`), `loadProject`, `train`, `plan`, `forward`, the weights format (`encode`, `decode`, `dequantize`, `toWeightsFile`), the diagnostic registry, the `MODEL_CARD.md` and `RESULTS.md` renderers, and the harness types |

`gpu-engine` exports a fixed list of types, written out in `src/index.ts`: the definition (`ModelDefinition`, `TokensInput`, `FeatureRow`, `ShapeRow`, `HashRow`, `FlagRow`, `Layer`, `LayerKind`, `EmbedLayer`, `ConvLayer`, `BiScanLayer`, `DenseLayer`, `Activation`, `Head`, `HeadKind`, `TagHead`, `PooledClassHead`, `PooledValuesHead`, `RetrieveHead`, `Int6Quantization`, `Budgets`), the eval (`EvalDefinition`, `EvalInput`, `EvalSets`, `SealedSet`, `SetKind`, `DatasetDefinition`, `DatasetGenerator`, `Example`, `Gold`, `Random`, `TrainOptions`, `EvalGate`, `ParityOptions`, `ShipOptions`) and the runtime (`ModelInput`, `ModelOutput`, `HeadOutput`, `RetrieveMatch`, `TableRow`, `Token`, `LoadOptions`, `AvailabilityOptions`, `GpuEntryPoint`, `GpuDevice`, `Model`, `RunOptions`, `RunResult`, `RunError`, `RunCode`, `Diagnostic`, `DiagnosticCode`, `Inspection`, `Availability`, `Backend`, `BackendRequest`). The types of the plan, the weights file, training and the harness files (`ModelPlan`, `CanonicalDefinition`, `WeightsFile`, `TrainResult`, `Project`, `CommandContext`, `TriesRow`, `ReadsRow`, `Report`, `ParityFile` and the rest) come from `gpu-engine/harness` only.

Nothing reachable from `gpu-engine` (`src/index.ts`) imports a `node:` module or another package: every runtime import uses a literal relative path inside `src/`, and `test/dependencies.test.ts` walks the graph to check it. That code is bundled into every shipped model and counts toward its `ship.brotliBytes`. The harness, the trainer and the CLI run only in Node, on the machine that trains, and MAY import the packages listed in `dependencies`. The package needs Node 24 or later (`engines.node`), and a Node built-in, such as `fs.glob`, comes before a package. The `gpu-engine` executable is the CLI below.

```ts
// my-model.model.ts
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'my-model',
  input: f.tokens({ max: 64, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed({ size: 20 }), l.conv({ taps: 3 }), l.biScan({ size: 20 }), l.dense({ size: 20, activation: 'relu' })],
  head: h.tag({ labels: ['start', 'inside', 'none'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
})

// my-model.eval.ts
import { defineDataset, defineEval, sealed } from 'gpu-engine'
import model from './my-model.model.ts'

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset({
    seed: 1,
    minSize: { train: 2_000, dev: 300, test: 300 },
    generate: { train, dev, test }, // optional: seeded generators, each (random) => examples
  }),
  train: { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 }, // retrieve: also negatives
  decode: (raw, input) => toResult(raw, input), // optional: head output to your typed result
  metric: (pred, gold) => exactMatch(pred, gold),
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 8_000, files: ['dist/index.mjs', 'dist/index.d.mts'] }, // optional
  table: 'data/table.jsonl', // retrieve heads only
})

// in an app, browser or Node
const model = await loadModel(weights, { backend: 'auto', definition }) // also: gpu, table
const [error, out] = await model.run(input) // retrieve heads: also run(input, { limit: 10 })
model.inspect() // { backend, reason, bytes, macs, inputMax?, head? }
await model.destroy() // frees the GPU buffers and device; later runs return RUN_MODEL_DESTROYED
```

Nothing in `defineEval` is defaulted: training, the gate and parity are always written out.

- `defineEval(model, definition)` takes the model definition first, the model file's default export, and types the eval from it, so an eval file writes no type arguments. `decode` receives `ModelOutput<typeof model>`, the head output: the tag labels per token, one pooled label, the pooled values or a retrieve ranking. The input that `decode` and each baseline receive is `EvalInput<typeof model>`: `string` for a model without flag rows, else `string | { text, flags? }` with the declared flag names. The result type is what `decode` returns, and it types `metric`, each baseline and the generators; without `decode` it is the head output, `ModelOutput<typeof model>`, so a `metric` or baseline written for another type does not typecheck, and an eval already typed with the head output as its result, whose `decode` is optional, is accepted; TypeScript reads an inline `decode` before an inline `metric` only when it comes first, so `decode` is written before `metric`. It returns `definition` unchanged after its checks; a first argument that is not a model definition, or a missing second one (the form without the model), is `DEFINE_EVAL_MODEL`. `loadProject` runs the same checks again on the model file's default export.
- For a model without flag rows the harness hands `decode` and the baselines the row's text, so a row written as `{ "input": { "text": ... } }` reaches them as a string; for a model with flag rows they get the input as the row holds it.

`defineEval` checks every option at define time, so a bad value never reaches training or scoring as an uncoded error. Each check throws with a fix from `src/runtime-errors.ts`, or `src/load-errors.ts` for a code `loadModel` can also report:

| Code                    | When                                                                                                                                                                                                                                                                                                                   |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DEFINE_SET_FOLDER`     | A set path or `table` is outside its folder (below)                                                                                                                                                                                                                                                                    |
| `DEFINE_DATA_INVALID`   | `data.seed` is not a safe integer, `data.minSize.train`, `.dev` or `.test` is not a positive integer, or a `data.generate` entry is not a function                                                                                                                                                                     |
| `DEFINE_TRAIN_INVALID`  | `train.seeds` is empty, holds a value that is not a safe integer or repeats a seed; `epochs` or `batch` is not a positive integer; `learningRate` or `budgetSeconds` is not a finite number above 0; `warmup` is not a finite number from 0 up to, not including, 1; `negatives` is present and not a positive integer |
| `DEFINE_GATE_INVALID`   | `gate.floors` is not `'promoted'`, or `gate.noise` is not a finite number of at least 0                                                                                                                                                                                                                                |
| `DEFINE_PARITY_INVALID` | `parity` is not an object, or `parity.tolerance` is not a finite number of at least 0                                                                                                                                                                                                                                  |
| `DEFINE_SHIP_INVALID`   | `ship` is present and `ship.brotliBytes` is not a positive integer, or `ship.files` is not a non-empty list of non-empty paths                                                                                                                                                                                         |
| `DEFINE_EVAL_INVALID`   | `metric` is not a function, `decode` is present and not a function, or `baselines` is not an object of functions                                                                                                                                                                                                       |

A `retrieve` model's `train` also needs `negatives` (`DEFINE_TRAIN_INVALID`). `loadProject` runs `defineEval` again on the eval file's export, so an object written without it gets the same checks, and the trainer applies the train checks again for callers of `train`, with the same code.

- `sets` MUST point inside `data/train/`, `data/dev/` and `data/test/`; any other folder throws `DEFINE_SET_FOLDER` at define time. A set path is written in normal form: no `.` or `..` segment, no empty segment and no leading `./`, so `data/train/../test/*.jsonl` is `DEFINE_SET_FOLDER`. One file is one named set. `table` MUST be a relative path inside the package that points outside those three folders once normalised (POSIX `normalize`, so `./data/test/main.jsonl` and `data/dev/../test/main.jsonl` count as `data/test/`), also `DEFINE_SET_FOLDER`. Set patterns support only `*` and `?` as wildcards; all other filename characters are literal. Wildcards MAY appear in the file name only, a wildcard in the folder is `DEFINE_SET_FOLDER`, and a wildcard does not match a leading `.`. Listing a folder reads names only and opens no file, so it is allowed on the test folder. A folder that holds any file, a dotfile included, counts as written for the data step.
- A data row is one JSON object per line: `{ "input": text | { text, flags }, "gold": tags[] | label | number[] | rowId[], "expect"?: result, "group"?: string, "vocab"?: string[] }`. `rowId[]` is the ids of the table rows that answer a `retrieve` input. `flags` holds one boolean per token for each declared flag row. `group` and `vocab` feed the group and vocabulary checks (section 7).
- Scores sit in one table per set: the model is `metric(decode(model(input)), expect ?? decode(gold))`, each baseline is `metric(baseline(input), ...)`, and the oracle is `metric(decode(gold), ...)`, the ceiling the decode step allows.
- `loadModel(weights, options)` never rejects. `options.backend` is `'auto' | 'webgpu' | 'cpu'`. `definition` types the result and is checked against the hash in the file. `gpu` is a WebGPU entry point for hosts without `navigator.gpu`, such as Node with the `webgpu` package. `table` holds the `{ id, text }` rows a retrieve head scores against, and its ids type the ranking `run` returns.
- `run(input, options?)` takes `RunOptions`, `{ limit? }`, only on a model whose definition has a `retrieve` head or is not known: with a `tag` or `pooled` definition a second argument does not typecheck.
- `train.negatives` is the number of other table rows a `retrieve` head trains against per example. Only a `retrieve` head reads it, and it needs it.

```sh
gpu-engine new my-model --head tag     # package, AGENTS.md, SPEC.md
gpu-engine loop --log "hidden 12"      # data, train, dev benchmark, appends a try
gpu-engine loop --fail                 # lists the dev examples the candidate gets wrong
gpu-engine loop --mark dropped         # records kept or dropped on the last try
gpu-engine promote                     # the only command that reads the test set
gpu-engine promote --verify            # the CI gate: checks the promotion without reading test data
gpu-engine promote --seal              # level 3: encrypts the test set (section 7)
gpu-engine promote --scan              # scans the files the promote workflow commits for test inputs
gpu-engine parity                      # trainer = CPU = WGSL
gpu-engine inspect "some input text"   # tokens, features, tags, decoded result, backend
gpu-engine build                       # dist/index.mjs (imports nothing) and dist/index.d.mts
gpu-engine doctor                      # diagnostic codes, each with a fix
```

`gpu-engine --version` (or `-v`) prints the package version and exits 0. An argument that starts with `--`, and `-h`, is a flag; every argument after a lone `--` is a positional, so `gpu-engine inspect -- "--help me"` inspects that text. A flag that takes a value takes the next argument or the text after `=`; a next argument that would itself be a flag (`--...` or `-h`) is `CLI_FLAG_INVALID`, so `loop --log --fail` never logs `--fail` as the idea, and `--log=--fail` does.

Every command takes `--dir <path>`; `docs/cli.md` lists every flag. A flag the command would ignore or cannot combine is `CLI_FLAG_INVALID`, and nothing runs: `promote --verify` with `--seal` or `--key-out`, `promote --scan` with `--verify`, `--seal` or `--key-out`, `--key-out` without `--seal`, `loop --set` without `--fail`, `loop --fail` with `--log` or `--status`, `loop --mark` with any flag but `--dir`, and a flag given twice.

API style rules:

- `defineX()` functions are plain functions. They know nothing about the host app.
- The public surface stays small.
- Results are `[error, data]` and never throw at run time. Definition errors throw at define time.
- Diagnostic codes are named `<PREFIX>_<WHAT_FAILED>`, for example `DATA_SPLIT_OVERLAP`. Each has a why and a fix. The codes the runtime reports (`DEFINE_*`, `WEIGHTS_*`, `RUN_*`, and the `DATA_ROW_INVALID` and `DATA_LABEL_UNKNOWN` that head code throws) are registered in `src/runtime-errors.ts`, so a shipped model carries the text of those codes only, and a run-time error still has its why and fix. `src/errors.ts` adds every other code and is the full registry that the harness, the CLI and the docs read. `docs/diagnostics.md` lists every code with its why and fix; `pnpm docs:diagnostics` writes it from the registry, and a test fails when the two differ.
- Types are inferred from the definition. The labels of a head type the result.
- Every part of a model definition is written with one builder, and every builder takes one options object whose keys are the fields of the part it returns, named as in the definition JSON. A part with no fields takes no argument. The builders are `features.tokens({ max, rows })`, `features.shape()`, `features.hash({ buckets, k })`, `features.flag({ name })`, `layers.embed({ size })`, `layers.conv({ taps })`, `layers.biScan({ size })`, `layers.dense({ size, activation })`, `heads.tag({ labels })`, `heads.pooled({ labels })` or `heads.pooled({ outputs })`, `heads.retrieve({ size })` and `int6({ qatFrom })`. A builder returns `{ kind, ...fields }` with the fields in that order, the plain object the definition JSON holds, copies no key it does not name, fills in no default and checks nothing: `defineModel` checks the whole definition (Definition-time checks). No builder takes a positional argument, so a call names every number it sets, a model file reads the same as its definition JSON, and a new field never shifts an argument. A part written as a plain object is the same definition; templates, examples and the docs use the builders. `budgets` is a plain object, and `sealed(path)` marks a set path in the eval file, not a part of the model.
- A `pooled` head is one kind in both forms. The op, its tensors, its plan and its WGSL are the same; `labels` or `outputs` changes only the loss, the gold and the decode. `heads.pooled` takes exactly one of them: both or neither is a type error, and in plain JavaScript `DEFINE_HEAD_LABELS` at define time.
- `inspect` shows what would happen before or after it happens.

## 12. Agent support

- `gpu-engine new` writes an `AGENTS.md` that points at the model's `SPEC.md`.
- The npm package ships its docs as Markdown. It ships no agent skill: an agent reads `AGENTS.md`, `llms.txt` and the docs.
- The package ships `llms.txt` at its root, an index of the docs for agents.
- `llms.txt` links every Markdown file directly in `docs/`. The README links the site for the docs and has no docs index.
- The README, `docs/cli.md` and the steps `new` prints give one quick start, written for npm: `npx gpu-engine@latest new <name> --head <kind>`, install, `doctor`, `loop`, `promote`, `npm run build`. The README starts with what the library is, then the requirements (Node 24 or later for the harness and CLI; the CPU runtime is the v0.1 runtime and WebGPU is experimental), the quick start, how an app imports the built package, and the status in a few lines that link to the examples' `RESULTS.md`. `package.json` `homepage` is `https://gpu-engine.dev`.

### Docs site

- The site lives in `docs/`, a private Nuxt app with its own `package.json` and lockfile, outside the pnpm workspace and the published package. The package ships the library docs, `docs/*.md` and `docs/measurements/`, and nothing else from `docs/`.
- It is published at `https://gpu-engine.dev` on every push to `main`. Canonical links, the sitemap, `llms.txt` and the raw Markdown pages use that origin.
- The site is linked to the hosted console of its tooling, which edits its pages through the CMS. People that the console signs in to the site get a tools pill on every page, with a link that opens the site in the console. Nobody else can sign in: the site has no sign-in method of its own, and a visitor without a session sees no console link.
- Every page has Comments in that same tools pill, so a signed-in reviewer sees one pill. Reviewers can pin a thread on a page, reply, and resolve it; guests the console invites get the roles of their invite. The docs Worker serves the Comments API and keeps the threads in the site's database, whose migrations the deploy applies. A visitor without a session gets no Comments toolbar and no Comments requests.
- `docs/layers.md` and `docs/diagnostics.md` stay the library's references. The site writes its Layers and Diagnostics pages from them at build time, without the sentences written for the library repository: how `docs/diagnostics.md` is generated, and the repository test files a claim names.
- A page that describes behaviour that is not implemented says so and names its milestone from section 15.
- The home page says what gpu-engine is for, in two paths: build your own tiny model (a prompt to paste into a coding agent and the install command, then the quick start), and see what others built (the Ecosystem page). No page opens with a release-status note; the Status page holds the milestones, the adapters that ran and the open questions.
- The home page counts the clicks on the copy buttons of its prompt and its install command, since a copy is the home page's conversion. A click sends one request that names only the tab, `agents` or `humans`, and the docs Worker adds one to that tab's count in the site's database. The count stores no cookie, IP address, user agent, time or anything else about the visitor, and the site sets nothing in the browser for it. A request for any other name changes nothing. A failed request changes nothing on the page. The console's Databases section shows the counts.
- The playground runs promoted examples from `examples/` in the browser on the CPU, through `playground/render.ts`, and gets only the runtime entry, never the harness or the CLI. It MUST NOT train or run `promote`, and MUST NOT list, open, export or print anything under `data/test/`. Its copies of the examples hold only the files `example.json` names, never `train.ts` or anything under `data/`.
- The playground fits a phone. At 390 CSS pixels wide, every control stays on screen and the page does not scroll sideways.
- The Ecosystem page at `/ecosystem` lists tiny models that run in the browser on WebGPU, the CPU or both, the toolkits for building them and the integrations that ship them, as one list per category and one for integrations, never tables. Each entry is two lines: the project's logo, its name, its repository slug as code text, its description and its links (demo or docs, then npm), then its facts as comark text badges in the default style: for an integration the project it uses, parameters, weight size and precision, and where it runs, WebGPU first with any other backend named as its fallback (`WebGPU with CPU fallback`), plus an `archived` badge in the warning color when the repository is archived. Stars, downloads and push dates stay in `docs/ecosystem.json` and are not printed. The logo is the project's `icon` from the list repository (`icons/<owner>--<repo>.<ext>`: its homepage icon, else its owner's GitHub avatar), which the sync copies to `docs/public/ecosystem/` and the page shows as a decorative 20px image without zoom; the sync leaves out, and nulls the `icon` of, any file that is missing, is not PNG, ICO, JPEG, GIF, WebP or an SVG that draws only shapes (no script, event handler, embedded document or outside reference), or is an SVG whose text matches the banned-name pattern, and removes files no entry uses. `pnpm leak` checks those files as published content, without the docs-code exception. A fact that is not known is left out, never printed as n/a. Parameter counts and weight sizes follow one number rule, kept by copy in the list repository so both print the same figures: a count under 1000 exactly, under 100K as K with one decimal and no trailing `.0`, under 1M as integer K, then M with one decimal and no trailing `.0`, where a count that rounds to 1000K (999,500 and up) already prints as M (`1M`); weights as kB of 1000 bytes, with one decimal under 100 kB and an integer from there, then as MB with one decimal and no trailing `.0` once they round to 1000 kB (999,500 bytes prints `1 MB`). It is generated at build time from `docs/ecosystem.json`, which `pnpm ecosystem` in `docs/` syncs from `projects.json` in the private list repository `onmax/awesome-tiny-webgpu-models` (or from a local file given as its argument); the file is never edited by hand. A project links to its homepage and its npm page, never to github.com, and shows its repository slug as text. The sync drops every entry whose record matches the banned-name pattern of `pnpm leak`, which it loads the same way (`GPU_ENGINE_LEAK_PATTERN` or `~/.config/gpu-engine/leak-pattern`, through `scripts/leak-pattern.ts`), and logs how many it dropped and their indexes in `projects.json`, never the matched text. It matches the pattern without the `docs-code-allowed` exception against the whole record and each formatted record line, both before and after homepage normalization, and then against every line of the file it would write, exiting 1 and writing nothing when a line outside every dropped record still matches, so a sync that succeeds writes a file `pnpm leak` accepts. `pnpm leak` checks `docs/ecosystem.json` as published content, without that exception, since the page renders it. A pattern whose `banned` or `docs-code-allowed` line is empty, or whose `banned` regex matches empty text, is invalid for both. It exits 2 and writes nothing when no valid pattern is available, without printing the pattern. It exits 1 and writes nothing when the file is not `{ refreshedAt, projects: [...] }` or any kept entry fails the shape check. Every date-time is ISO 8601 with a time and a zone (`2026-11-22T15:29:46Z`) and names a real calendar date and time, so `2026-02-30T08:00:00Z` fails. A homepage starts with `https://`, is an absolute URL whose host is not github.com or a subdomain of it, with no whitespace, `(`, `)`, `<`, `>` or `\` in it or in its parsed form; an npm name follows npm's package-name rule. The sync stores each homepage as its parsed absolute URL, the form the page links (with `&` written as `&amp;`), after checking both forms for banned names, so the link reaches the validated destination with its query intact; a homepage in `docs/ecosystem.json` that is not in that form fails the shape check. A name, description or precision that contains `github.com` in any case fails the shape check, and the page escapes Markdown, HTML and component syntax in every string it prints, with line breaks turned into spaces.

- The Ecosystem sync also matches each SVG line as `pnpm leak` does and checks the snapshot again after setting rejected icons to `null`, before replacing any files.
- Ecosystem SVGs use an allowlist of passive drawing and label elements, presentation attributes and local fill/stroke color rules. The sync rejects other XML instructions and CSS rather than publishing them.

### New

`gpu-engine new <name> --head tag|pooled|retrieve [--dir <path>]` writes a model package into `<dir>/<name>`, `--dir` defaulting to the working directory. The files come from the package's `templates/` folder: the files every package shares, then the starter of the head kind. It writes:

| File                                          | What it holds                                                                                                                                                                                                                                                                     |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `<name>.model.ts`                             | `defineModel` with a small net for the head and its budgets                                                                                                                                                                                                                       |
| `<name>.eval.ts`                              | `defineEval` with a seeded generator per set, a rule baseline, the metric, the decode, the gate, parity and ship options                                                                                                                                                          |
| `src/decode.ts`                               | the decode from the head output to the result, shared by the eval and the shipped entry                                                                                                                                                                                           |
| `src/index.ts`                                | the shipped entry: `load({ backend, gpu?, device? })` loads the promoted weights and returns `run(text)`, which gives `[error, result]` after the decode, `inspect()` and `destroy()`                                                                                             |
| `src/weights.ts`                              | an empty `weightsHex` until `promote` writes the promoted weights there as lowercase hex                                                                                                                                                                                          |
| `AGENTS.md`                                   | the five rules below, pointing at `SPEC.md` and the library's docs                                                                                                                                                                                                                |
| `SPEC.md`                                     | the model's task, data, metric, baseline and how it ships                                                                                                                                                                                                                         |
| `.github/workflows/ci.yml`                    | the gate: build, `doctor`, then `promote --verify` once `report.json` exists, under `set -euo pipefail`                                                                                                                                                                           |
| `package.json`, `tsconfig.json`, `.gitignore` | `private`, no `dependencies`, `gpu-engine` at the version that wrote it and `typescript` as devDependencies, `exports` with `types`, the `build` script (`gpu-engine build`) and the `typecheck` script (`tsc -p .`); `.gitignore` holds `node_modules`, `dist` and `.gpu-engine` |
| `data/table.jsonl`, `src/table.ts`            | `retrieve` only: the table rows, and the same rows as a module for the shipped entry, which `gpu-engine build` rewrites from the eval's `table`                                                                                                                                   |

It writes no data and no data folder: the generators run on the first `loop`, which writes `data/train/`, `data/dev/` and `data/test/`. It then prints the steps that work from there: `cd` into the package, install gpu-engine, `npx gpu-engine doctor` and `npx gpu-engine loop --log "starter"`. The install step is `npm install`, which installs the `gpu-engine` devDependency from npm. Each starter's three sets use their own sentence frames or their own domain as `group` and their own words as `vocab`, so the generated data passes every section 7 check, and a fresh package passes `doctor` and `loop`. `webgpu` is not a devDependency; `parity` names it in its fix when it is missing.

Each starter leaves room to tune. Its first `loop` trains at least two seeds and, on every dev set, scores the model at least 0.2 above each rule baseline and at most 0.95, because part of its data needs a layer the starter leaves out: the `tag` and `pooled` starters need words farther away than `conv` reaches (`biScan` adds them), and the `retrieve` starter needs the words next to a dish name (`conv` adds them). Its `gate.noise` is at or above the seed spread of that first loop. The first `loop` takes a few seconds.

npm drops `.gitignore` from a packed folder, so the templates hold it as `gitignore`, and `.github`, `package.json` and `tsconfig.json` as `github`, `package.template.json` and `tsconfig.template.json`, so they do not act on gpu-engine's own tools; `new` renames them on write. The model name must match `^[a-z][a-z0-9-]{0,63}$`, since it names the package, the files and the weights, else `NEW_NAME_INVALID`. `new` never overwrites: a target folder that holds any file is `NEW_TARGET_EXISTS`.

Rules for agents, written into every scaffolded `AGENTS.md`:

- Tune on dev.
- Read scores from the promoted report, never from memory.
- Make one change per try.
- Log every try, kept or dropped.
- Never open the test set.

### Document search experiment

After building the package, run `node examples/document-search/bench.ts` from the root. Pass an integer argument to change the training seed (default 1). This CPU experiment compares fuzzy BM25, the frozen command-search tower, the same architecture trained from scratch on documentation, and reciprocal rank fusion of BM25 and the local tower (offset 10). All methods see the same first 12 words starting at each level-two heading. Use normalized English words for queries and sections. Group matching headings and heading words into multi-answer training rows. Use body words for checkpoint selection and separate hand-written development queries for hit rates at 1 and 5. These are exploratory measurements only. No sealed data, promotion or shipped entry.

Report training time, encoded weight bytes, index construction, warm search per method and single-section append and replacement latency. Repeat sections to 5,000 rows for timing only. With weights fixed, appending or replacing one row must give the same rankings as rebuilding. Append doubles vector capacity when full. Report the first growth separately from warmed appends. A changed tower requires a complete new index.

The same run trains a second, shared tower on synthetic technical documents and paraphrases outside the target collection. Each source row supplies two training questions and one checkpoint query. Neither target documents nor their probes enter this training. Report source training and development hits for both the selected and last checkpoints as fit diagnostics only. Use only the selected checkpoint for transfer. Count distinct target query words present in the source documents or training inputs. Compare the shared tower both frozen and with a query-only linear map fitted to the local heading examples. Initialize the map to identity and run ten passes with Adam at 0.001 against all target sections. The map changes no stored document vectors. Report the fit time and raw map bytes separately. Compare neural and fused rankings over seeds 1 through 5 without selecting a seed on the probes.

A third run asks whether far more public data closes the gap. `node examples/document-search/pretrain.ts [--seed 1] [--pairs n] [--teacher]` trains one shared tower on 50,000 to 100,000 public query and passage pairs. The tower is one embedding of 8,192 hash buckets and 64 dimensions under the retrieve head, with int6 weights under 500,000 bytes, and reads at most 32 tokens. It runs on the CPU with the library's forward pass, backward passes, optimizer and quantization, and only the batching is its own.

- The data stays outside the repository, in `.cache/experiment3` or the folder `DOCUMENT_SEARCH_DATA` names. `train.jsonl` and `dev.jsonl` hold one `{ "query": string, "text": string }` per line. `provenance.json` names the source, its revision, its licence and the filters. `corpus-ready` is written last, and nothing reads the files without it.
- `examples/document-search/corpus.ts` reads the pairs. Text is normalized with the same English words as the benchmark. Equal passages become one candidate, and a query with several passages becomes one row with several gold ids. A development query or passage never appears in training.
- A batch scores every query against every distinct gold passage of the batch. Every candidate that answers the query counts as right, so no right answer is used as a negative. The loss is the retrieve head's. Embedding rows that a training word reaches start uniform in [-0.1, 0.1), because equal vectors would make the gradients of such a batch cancel. Other rows stay zero.
- With `--teacher`, half of the target is a larger public embedding model's softmax over the same batch candidates. Its vectors are computed once before training, outside this repository, as raw 32-bit floats in `teacher-queries.f32` and `teacher-texts.f32`, one row per training query and per training passage, with the vector size in `teacher.json`. The teacher never sees the target sections or the probes.
- Training leaves out a random share of the words of every text, drawn again for each batch, so a pair is never memorized whole. At least one word stays.
- After each epoch the tower is quantized and ranked on the source development set, and the best ranking is kept. Report its hit rates at 1 and 5 there next to fuzzy BM25, as a check on the tower. A recipe is chosen on this set only, never on the probes.
- The benchmark reads every finished run in that folder and adds four methods per run: the tower frozen, fused with BM25, with the query-only map and with both. The map recipe, the 36 probes and the sections are unchanged. The first 12 words of a section stay the main comparison. The older towers read no further, so only BM25 and the new tower are also reported on the first 32 words.
- Report the pair count, seed, wall-clock training time and encoded bytes of each run, and build, query and edit times for the 64 dimension tower at the original section count and at 5,000 rows. A smaller `--pairs` run shows the effect of scale.

A wider evaluation checks those towers on more queries than the 36 probes. `node examples/document-search/eval.ts [words]` reads every folder under `eval/` in the same data folder and scores every finished run on it, with sections cut to 12 words unless the argument says otherwise.

- A set is one folder: `docs/` holds the Markdown pages of one public documentation site at a named revision, `queries.jsonl` holds one `{ "heading": string, "group": string, "query": string }` per line, and `provenance.json` names the source, its revision and its licence. The sets stay outside the repository.
- Sections are cut at level-two headings as in the benchmark. A query names its section by heading, compared as normalized words, and the heading must name exactly one section.
- The target sections of a set are drawn at random among sections with a heading no other section has and at least 30 body words. Whoever writes the queries reads only that set's pages, never a tower, its training data or a result. Each target gets one query per group: `keywords`, `typos`, `phrases` (a description with none of the heading's words) and `questions` (a free question).
- The query-only map of each run is fitted per set on that set's headings, as in the benchmark. A query equal to one of those fitting inputs is left out and counted.
- Report hits at 1 and 5 per run for BM25, the tower, their fusion, and both with the map, per set, per group over every set, and over everything. Beside each method report the queries where it is right at 1 and BM25 is not, the reverse, and the exact two-sided sign test over those two counts.
- Two more methods use the tower only where BM25 is weak. `filled` keeps the BM25 ranking and appends the tower's order for the sections BM25 did not match, so the tower answers alone only when no query word matches. `gated` takes the fused ranking when the BM25 score of the first result is at most a cut, and the BM25 ranking otherwise. The cut for a set is the whole number from 0 to 16 with the most hits at 1 on the other sets, the lowest on a tie, or none when no cut beats BM25. Report the cut chosen for each set.
- No recipe, run or seed is chosen on these sets. The cut of a set is the one exception, and it never sees that set.

A fourth run asks whether word pieces help, since a word tower gives a misspelled or unseen word a bucket unrelated to the right one. `pretrain.ts --subwords` trains the same tower on texts where every word is followed by its letter trigrams.

- A word of three letters or more is written between two edge marks and every run of three characters becomes one more token, so `login` adds `ølo`, `log`, `ogi`, `gin` and `inø`. A shorter word stays alone. The pieces are plain tokens, hashed into the same 8,192 buckets as the words, so the library and the weight bytes do not change.
- The tower reads at most 192 tokens, which is about 25 words with their trigrams. A longer text is cut there.
- Word dropout acts on the written tokens, so it leaves out words and trigrams independently.
- The run name starts with `subwords-`. The index writes a text out the same way when the model of a run is named `document-search-subwords`, so the benchmark and the wider evaluation score these runs with no other change.
- The recipe is the word tower's, unchanged, and is not tuned on the wider evaluation.

Outcome of the document search experiments: the search the examples recommend is fuzzy BM25 over an incremental index, with no trained tower.

- No tower of 400 KB beat BM25 on the 800 queries at 12 words or at 32. The best one, over words and trigrams with the larger model's guidance, tied BM25 at 12 words (187 right at rank 1 against 190) and lost at 32 (215 to 232 against 282).
- A public sentence embedding model (all-MiniLM-L6-v2, 384 dimensions, read as a reference and not shipped) fused with BM25 gave 216 to 218 at 12 words, 298 to 304 at 32 and 402 to 406 at 120, against 190, 282 and 414. It helps on free questions and on descriptions without the heading's words. It does not help on typos or keywords, and on sections of 120 words it ties.
- Its int8 weights are 23 MB. Embedding sections took 4 to 23 ms each on one CPU thread, from 12 to 120 words, with the machine busy, and a query about 3 ms. It runs in native code and was not timed in a browser.
- A model is worth shipping only where free questions over short sections matter more than that download and an index time of seconds. Nothing in the examples depends on it.

### Examples and the playground runner

`examples/<id>/` holds a small trained model the docs show and run: `<id>.model.ts`, `train.ts` (exports `title`, `options`, `rows(split, random)` and, for a `retrieve` head, `table`), `input.txt` with one input per line, the trained `weights.bin`, and `example.json`, which names those files and holds `trained`, the fingerprint of the model file the weights came from. `pnpm examples [id ...]` trains each example with `train`, prints the weights' Brotli bytes next to `budgets.brotliBytes`, checks them on the built package, and writes `weights.bin` and `example.json`. An example whose weights exceed `budgets.brotliBytes` writes nothing, and the command exits 1. The weights are committed: a few kilobytes each, so the docs build trains nothing. A test fails when a committed model file no longer matches its weights.

`examples/browser-demo/` is a static page, with no framework and no runtime dependency, that runs the promoted `examples/tag` and `examples/retrieve` models in a browser on both backends, so CPU and WGSL can be compared on a real GPU in a real browser. `node build.ts` in that folder runs `gpu-engine build` in `examples/tag` and `examples/retrieve`, then bundles `src/page.ts` with the same bundler into `dist/page.mjs`, which `index.html` loads; the examples' entries import the root's built `dist/`. The page imports the two built packages by name (`unit-phrases` and `command-lookup`, linked as workspace packages, whose `exports` name `dist/index.mjs`), and every decoded result and timing comes from their `load` and `run`, the path an app runs. The public `run` returns a tag model's labels, not its logits, so for the logits and the head output the page loads each model a second time with `loadModel` and the internal `runLogits` (what `gpu-engine parity` compares) from the library source, on the weights and table the package bundles. The repository's `tsconfig.json` maps the two names to the examples' `src/index.ts`, as it maps `gpu-engine` to `src/`, so it typechecks before anything is built. `node serve.ts` serves the folder on `127.0.0.1`, a secure context, so `navigator.gpu` exists where the browser has WebGPU, and cross-origin isolated, so `performance.now` is fine enough to time one run.

- The page loads each model twice, `backend: 'cpu'` and `backend: 'webgpu'` with `navigator.gpu`, and runs a fixed list of 20 dev inputs per model through both; it never reads a test row, and a test checks that every input is the input of a dev row. It shows the adapter (`adapter.info` vendor, architecture and description), `navigator.userAgent`, each input's decoded results side by side, the largest logit difference (a retrieve model: the score of every table row), the load time, the first run and the median and total of the timed runs per backend, and a pass or fail per model. A timed run that returns an error is not timed: the backend's timing counts it in `failed` beside the `runs` it timed, and the model's errors name its code and message.
- Each WebGPU load requests a fresh adapter and opens its device on that adapter, which no other load uses; the request counts toward the package's load time. A model's `adapters` names the adapter of each of its two devices: `shipped` for the built package (its decoded results and timings) and `logits` for the second load (its logits and head output). The top-level `adapter` is the adapter every device ran on, and `adapters` lists each distinct adapter the devices ran on, in the order they opened. When the devices ran on different adapters, `adapter` is null and the page says the adapter differs per device and names each model's adapters, so no timing or difference is credited to an adapter it did not run on. A result recorded before this rule has no `adapters`, and its `adapter` is the adapter the page found first, which opened no device.
- A model passes when both backends decode every input the same, no run returns an error (the timed runs included), every logit is finite, and the largest difference is within the example's parity tolerance (`parity.json`). Without WebGPU the CPU side still runs, and the model fails with the reason.
- The result is one JSON object: `window.result`, a "Copy JSON" button, and, when the URL has `?report`, a POST of the JSON to `/result`, which `serve.ts` writes to a file and prints, so an agent can read back a run in a browser it cannot script. A test runs the page's logic in Node on the CPU backend, and `pnpm test:gpu` runs it on both backends on the software adapter.
- A run on a real GPU is recorded in `docs/measurements/real-gpu-<date>.json`, the machine and the page's JSON of every run as it came back, and `real-gpu-<date>.md`, which names the machine, OS, browser and version, adapter, largest difference, decode differences and timings.

`playground/render.ts` exports `render(files): Promise<{ html, issues? }>`, where `files` maps a path in the example folder to text, or to bytes for the weights. It imports only the `gpu-engine` entry, reads nothing but `files`, and never throws.

- It runs each non-empty line of the input file on the CPU and returns HTML: tags per token for a `tag` head, the top 3 rows with their scores for a `retrieve` head, the class or the values for a `pooled` head. It picks the rendering from `model.inspect().head`, not from the shape of the output, so a tag line with no tokens renders as empty tags.
- The playground labels results with their input line numbers, including gaps for blank lines. Tag results show each token once. Rankings pair each query with its matches and label the scores. Empty input and token limits give guidance in the output as well as in Issues. When a file problem prevents all output, the page shows the last reported issue and directs the reader to Issues.
- An issue is `{ file?, line?, message }`. A missing or empty file, a table line that is not a `{ id, text }` row, a line longer than the loaded definition's `input.max` tokens (for any head), and a run error each give one; the lines that run still render. A retrieve example with no `table` setting gets an issue on `example.json`.
- The model file is not run, since the weights carry the definition. For declarative examples, the fingerprint ignores comments and formatting between source tokens, but preserves literal contents and token boundaries, including numeric literals. It recognizes division after a numeric literal. For ambiguous syntax such as other uses of `/`, interpolated templates, or unmatched quotes, it compares exact source text instead, so even comment or formatting edits can require retraining. When the fingerprint differs from `trained`, the result is one issue on the model file that says the model needs training, and the HTML shows that message instead of model output.

### Models

- `models/` holds the models this repository ships. Each is a private workspace package with the layout `gpu-engine new` writes, its own `SPEC.md`, tries log and sealed test set, and it is trained, promoted and verified there.
- A model publishes no npm package of its own. It ships in the gpu-engine package as the subpath of its name, `gpu-engine/<name>`, with its own entry in the root build that shares the runtime chunk. The `gpu-engine` entry never imports a model, so an app loads only the models it imports.
- A model MUST have a `report.json`. CI runs `doctor`, `promote --verify` and `parity` on each one, as on the examples.
- `gpu-engine/month-range` reads a short English phrase, such as `last 6 months` or `Q3 2026`, as a range of months.

## 13. Prior art

- [vercel-labs/gpu-lexer](https://github.com/vercel-labs/gpu-lexer): a syntax lexer on WebGPU with one small model for every language. We take the CPU pass with hashed features, the bidirectional affine scans and 6-bit weights.
- [arikchakma/gpu-time](https://github.com/arikchakma/gpu-time): parses English time expressions on CPU or WebGPU, then resolves the predicted roles in TypeScript. We take tags followed by plain-code decoding, and an `auto` backend that picks the CPU for small batches.
- [manuschillerdev/gpu-cron](https://github.com/manuschillerdev/gpu-cron): turns English schedules into cron with an MLX-trained model on WebGPU. We take browser checks that compare WGSL outputs with quantized trainer fixtures.
- [safzanpirani/gpu-query](https://github.com/safzanpirani/gpu-query): parses search bar phrases into filters, with a TypeScript and a WGSL backend on the same int6 weights. We take one weights file for both backends and a measured CPU or GPU threshold.
- [AnandChowdhary/gpu-utils](https://github.com/AnandChowdhary/gpu-utils): a monorepo of tiny WebGPU packages with an internal shared runtime, a shared training package and a scaffold. The closest to a framework. We take shared layer families with parity-tested CPU and WGSL code, and `new` as a scaffold.
- [antfu/gpu-icons-search](https://github.com/antfu/gpu-icons-search): predicts related icon words on WebGPU by scoring a query against a word table. We take a promote step with ship gates and the query-against-table shape for `retrieve`.
- [arihantbansal/gpu-color](https://github.com/arihantbansal/gpu-color): turns color descriptions into hex codes in the browser, on CPU or WebGPU. We take it as an example of a whole-input-to-numbers model, the shape `pooled` covers.
- [aaronvanston/neural-flexbox](https://github.com/aaronvanston/neural-flexbox): a small learned approximation of one CSS flex row, compared with the browser's real layout. Another numeric output model, checked against a ground truth you can compute.
- [karpathy/autoresearch](https://github.com/karpathy/autoresearch): an agent edits only the training code while the evaluator stays read-only. We take that split as the reason the test set is sealed.
- [spaCy projects](https://spacy.io/usage/projects): a project config plus a lock file of checksums. We take data hashes that fail the gate when data changes.
- [fastText autotune](https://fasttext.cc/docs/en/autotune.html): hyperparameter search inside a model size limit. We take sweeps inside size budgets.
- [Chrome Decisions API explainer](https://github.com/explainers-by-googlers/decisions-api): on-device classification with an `availability()` check before creating a model. We take `availability()` for backends.

The [Ecosystem page](https://gpu-engine.dev/ecosystem) lists these projects and newer ones with their sizes and backends.

What is different here: each project above ships one model, and some share code between their own models. gpu-engine is a library for building your own, and the tool enforces the evaluation method (sealed test set, floors, data hashes, parity) instead of leaving it to each project's discipline.

## 14. Open questions

### Answered

- Does one harness cover the `retrieve` shape, where the input is scored against a table? Yes. It trains through `train`, is scored by `evaluate` and runs through `loadModel` with hooks every head could use: a `table` file in the eval with its own data checks and lock entry, `table` and `negatives` for `train`, and `table` for `loadModel`. No retrieve-only command or data layout was needed. The one retrieve-only path is inside the trainer, where a loss needs a tower pass per candidate row. `examples/retrieve` goes through the whole flow, `new` to `promote` and `parity`, like the other heads (milestone M6).
- What is the measured CPU or GPU threshold for single inputs? Measured on two adapters. On a software adapter (llvmpipe) on a shared 4-core VM, WebGPU beat the CPU in every cell only from 51314688 multiply-adds per run, the largest count measured (section 9, `docs/measurements/auto-threshold.md`). That measurement is noisy: earlier single-sweep runs gave 12828672 and 13074432. On one GPU (apple metal-3, Apple M4) it did from 847872, and `auto` uses 15.1 times that on hardware adapters (`docs/measurements/auto-threshold-hardware.md`). Other GPUs and real browsers: not run.
- How far does the TypeScript trainer scale? Far enough for every model in this repository: the examples train 3,519 to 131,888 parameters (the larger one is `examples/retrieve`, most of it embedding rows) in 2 to 49 seconds of training per promote, all seeds included, on a shared 4-core VM. Larger models were not tried; they SHOULD be trained elsewhere and exported into the weights format (section 5).
- Do WGSL templates per layer stay enough? Yes at these sizes: every layer and head runs as its own template, every example passes `parity`, and on the software adapter WebGPU already beats the CPU in some cells from 258048 multiply-adds per run. No fused kernel was needed. On a real GPU (Apple M1 in Chrome, `docs/measurements/real-gpu-2026-11-22.md`) the CPU ran the tag and retrieve examples 6 to 14 times faster than WebGPU per run, as `auto` predicts for models this small. On an Apple M4 through Dawn, WebGPU won from 847872 multiply-adds per run.

### Still open

- The CPU or GPU threshold on real GPUs and in real browsers, per device class. The threshold sweep has not run on a real GPU; one real GPU and browser (Apple M1, Chrome) ran the browser demo's parity and timings only (`docs/measurements/real-gpu-2026-11-22.md`).
- Can browser parity run in CI, not only locally? Not done: parity runs in Node on Dawn over lavapipe only.
- Where the TypeScript trainer stops being enough, and whether fused kernels pay off on real GPUs for larger models.

### Ideas, not planned

These are parked. Neither is designed.

- App-local models: a `*.model.ts` file that lives inside an application, for example in a `models/` folder, and trains on that application's own data. A framework plugin would retrain it at build time.
- Models from logs: a model trained from an application's own logs and retrained on a schedule, with the gate deciding whether a new model replaces the old one. Navigation prediction for prefetching is the example.

## 15. Milestones

`scripts/milestones.ts` (`pnpm milestones`) holds one end-to-end check per milestone, run against the built CLI. CI runs it with `--require M1,M2,M3,M4,M5,M6`, so every milestone stays required on every push. Every command that writes into an example (`parity`, `promote --verify`, each appending to `reads.jsonl`) runs on a temporary copy of it, and a milestone fails when it leaves `git status` of `examples/` different from how it found it.

`pnpm milestones --only M4` runs the named milestones and prints `skip` for the others; a required milestone that `--only` skips fails the run.

M4 packs this repository and installs the tarball, then for each head (`tag`, `pooled`, `retrieve`) runs what a package author and an app author do, from that install:

1. `new`, install the tarball, `doctor`, `loop`.
2. `promote` with `budgets.brotliBytes` one byte below the candidate's Brotli bytes exits 1 with `BUDGET_BYTES_EXCEEDED`, leaves no `examples` line in `reads.jsonl` and writes no `report.json`; then `promote` with the budget put back counts exactly one read.
3. `npm run build` (`gpu-engine build`), then `doctor` again with the ship checks.
4. `npm pack`, and a second temporary app installs the packed model package by name.
5. That app's `main.ts` imports `load`, `LoadOptions`, `Loaded` and `Result` from the package and passes `tsc` with `strict`, `exactOptionalPropertyTypes` and `skipLibCheck: false`, once with `lib: ["es2023"]` and Node's types only and once with `lib: ["es2023", "dom"]` and no Node types.
6. `node main.ts` runs the first dev input (never a test row) on the CPU, and its decoded result equals what `gpu-engine inspect` decodes for the same input in the model package; `inspect()` names the head; a run after `destroy()` returns `RUN_MODEL_DESTROYED`.

The retrieve package moves its table to `data/menu.jsonl` with renamed ids before the first `loop`, so the shipped module must hold the configured table: `report.json` records that file's SHA-256, `dist/index.mjs` holds every renamed id, and the app's result is one of them.

M4 does not check `private` in `package.json`. Dropping it is the release decision that starts release PRs, and the release verifies the tagged commit by running these milestones, so a check on the flag would block every release.

| Milestone | Scope                                                                        | Done when                                                                                                   | Status | How it was checked                                                                                                                                                                                                                                                                       |
| --------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| M0        | Repository skeleton, SPEC.md, AGENTS.md, public types                        | CI passes on `main` with check, typecheck, doctor, test and validate                                        | Done   | The `ci` job runs those five steps on every push                                                                                                                                                                                                                                         |
| M1        | Model kit for `tag` on CPU: featurizer, layers, trainer, QAT, weights format | A `tag` model trains, quantizes, saves, loads and runs on the CPU, and every layer passes its gradient test | Done   | `pnpm milestones` M1: a gradient test per layer and head, a QAT-trained tag model at >= 0.9 held-out accuracy through `loadModel`, byte-identical `encode(decode(bytes))`                                                                                                                |
| M2        | Harness: datasets, loop, gate, sealed test set, promote                      | `loop` runs in under a minute, and tests prove only `promote` reads the test set                            | Done   | `pnpm milestones` M2: `loop`, `promote` and `promote --verify` on a copy of `test/fixtures/project-tag`, and `test/harness` names every code section 7 names that `docs/diagnostics.md` documents                                                                                        |
| M3        | WGSL runtime and parity                                                      | `parity` passes in CI on Dawn over lavapipe for every layer and fixture                                     | Done   | `pnpm milestones` M3: `pnpm test:gpu` with a WGSL test per layer and head, and `parity` on a copy of every example with a `report.json`; the CI `gpu` job runs both on lavapipe                                                                                                          |
| M4        | Scaffold, docs, a shipped package                                            | `new` makes a package that passes its checks, builds, packs and runs in an app; the pack has `llms.txt`     | Done   | `pnpm milestones` M4, steps listed above the table: per head from the packed tarball, `new`, `loop`, a budget-failed promote with no reads, `promote`, `build`, `npm pack`, then an app installs the package, passes strict `tsc` for Node and DOM, runs one dev input, then destroys it |
| M5        | `pooled` head                                                                | A `pooled` example model goes through the whole pipeline to promote and parity                              | Done   | `pnpm milestones` M5 on `examples/pooled`: report rows, the model above every baseline on dev, then `promote --verify` and `parity` on a copy; the CI `gate` job runs `doctor` and `promote --verify` there                                                                              |
| M6        | `retrieve` head                                                              | A `retrieve` example model goes through the whole pipeline (section 14: one harness covers it)              | Done   | `pnpm milestones` M6 on `examples/retrieve`, the same checks as M5                                                                                                                                                                                                                       |
