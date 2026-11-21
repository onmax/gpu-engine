# Layers

The layer catalog is closed: `embed`, `conv`, `biScan`, `dense`. Each section says what the layer does, what it costs in bytes and multiply-adds, when it helps and when it does not. Widths are per token: `in` is the width the layer reads, `out` the width it writes, `n` the token count. Bytes are for int6 weights (6 bits per parameter, packed) before Brotli; the weights file adds a small header per tensor (SPEC.md section 5).

The contract every layer implements (forward, backward, WGSL bindings, numeric rules) is at the top of `src/kit/ops.ts`.

## dense

```ts
layers.dense(size, activation) // activation: 'relu' | 'tanh' | 'none'
```

What it does: a fully connected layer applied to each token on its own. For token `t`, `y[t] = act(W x[t] + b)` with `W` of shape `[size, in]` and `b` of length `size`. `out = size`. It mixes the channels of one token and never looks at other tokens.

| Cost                    | Formula                                         |
| ----------------------- | ----------------------------------------------- |
| Parameters              | `size * in + size`                              |
| Bytes (int6, packed)    | `ceil(6 * (size * in + size) / 8)`, two tensors |
| Multiply-adds per token | `size * in`                                     |

For example `dense(20, 'relu')` after a 40-wide `biScan`: 820 parameters, 615 bytes, 800 multiply-adds per token.

Initial values: weights uniform in `±sqrt(6 / in)` for `relu` (He) and `±sqrt(6 / (in + size))` for `tanh` and `none` (Glorot); biases zero.

When it helps:

- Between the sequence layers and the head, to combine what `conv` and `biScan` found into features the head can separate. One `dense` with `relu` or `tanh` gives the head a non-linear boundary instead of a linear one.
- To change width cheaply: shrink a wide `biScan` output (`2 * size`) before the head, which cuts the head's cost.

When it does not:

- It adds no context. If a token's label depends on its neighbours, add `conv` or `biScan`; a wider or deeper `dense` will not find what it cannot see.
- Its cost grows with `size * in`, the fastest-growing term in a small model. Two stacked `dense` layers rarely beat one wider one at the same byte budget on short inputs; try one first.
- `none` right before the head is a linear map the head already is (the head is linear too), so it only adds bytes. Use `relu` or `tanh` there, or drop the layer.
- `relu` units can die (stay at zero for every input) when the learning rate is high; if dev scores stall, try `tanh`.

WGSL: one pass, one invocation per (token, output channel), `ceil(n * size / 64)` workgroups of 64. Matches the CPU within 1e-5 on the software adapter (llvmpipe) for `n` = 1, 2 and the maximum token count (`test/gpu/dense.test.ts`). Real GPU: not run. Real browser: not run.
