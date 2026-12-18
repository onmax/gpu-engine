# Weights format

A gpu-engine weights file holds a model's definition and every tensor, so `loadModel(bytes)` needs nothing else. The same file runs on the CPU and on WebGPU. This page is for anyone who writes or reads the file without gpu-engine's code, such as an exporter from another trainer. [SPEC.md](../SPEC.md) section 5 (Byte layout) is the normative text; this page adds the tensor order, a worked example and an exporter checklist.

In code, `encode(file)` and `decode(bytes)` from `gpu-engine/harness` write and read it, and `encode(decode(bytes))` gives back the same bytes: the reader rejects anything the writer would not write.

## Layout

Format version 1. Little-endian. Every padding byte, reserved field and unused bit is zero. Offsets count from the start of the file.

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

A tensor record. Every record starts at a multiple of 4:

| Bytes   | Field                                                                            |
| ------- | -------------------------------------------------------------------------------- |
| 2       | u16 `L`, the byte length of the name                                             |
| `L`     | The tensor name in UTF-8, then zero bytes until the record is at a multiple of 4 |
| 1       | u8 bit width, `6` or `32`                                                        |
| 1       | u8 rank `R`                                                                      |
| 2       | u16 reserved, `0`                                                                |
| `4 * R` | u32 dimensions, outermost first                                                  |
| 4       | f32 scale: the int6 scale; `1` for float32 tensors                               |
| 4       | u32 payload bytes `P`: `ceil(6 * count / 8)` for bit width 6, `4 * count` for 32 |

A payload is `P` bytes, then zero bytes up to a multiple of 4.

- Bit width 32: the values as little-endian f32, row-major.
- Bit width 6: each value is stored as the code `level + 32` (1 to 63) in 6 bits, packed least significant bit first. Value `k` occupies bits `6k` to `6k + 5` of the payload, where bit `b` is bit `b mod 8` of byte `floor(b / 8)`, and bit 0 of the code comes first. Code 0 is invalid. The weight is `float32(level * scale)`.

A definition with `quant` stores every tensor at bit width 6; one without stores every tensor at bit width 32. A file never mixes them.

## Quantization

One symmetric scale per tensor: `scale = min(float32(max |w| / 31), 1.0976848951050486e37)`, `level = clamp(round(w / scale), -31, 31)` with JavaScript `Math.round` (halves round toward positive infinity). A tensor of zeros has scale 0 and every level 0. An exporter that trained in float must quantize this way, so that the weights the runtime decodes are the ones it scored.

The cap, float32 bits `0x7d042107`, is the largest scale whose `float32(31 * scale)` is finite. Only a tensor containing the largest float32 magnitude needs its computed scale lowered. Those extremes quantize to `+31` or `-31` and decode to the next smaller float32 magnitude. Other inputs can produce the capped scale directly.

A stored int6 scale may exceed the cap used to generate new tensors. The reader reports `WEIGHTS_FORMAT_INVALID` if an actual stored level multiplied by the scale rounds to a non-finite float32. The writer throws `RangeError` for the same invalid combination. Regenerate an older file if it pairs scale `0x7d042108` with level `+31` or `-31`.

## Definition JSON and hash

The JSON is the object `{ head, input, name, net, quant }` (`quant` only when the model has one; `budgets` is never part of it), keys sorted by code unit at every level, no whitespace, as `JSON.stringify` writes it. It is the definition as the builders return it, such as `{"kind":"embed","size":2}` for `layers.embed({ size: 2 })`.

The hash is two 32-bit FNV-1a lanes over the JSON's UTF-8 bytes, without the padding. Lane `j` starts at `basis_j = (2166136261 + j * 2654435769) mod 2^32`, so lane 0 starts at `0x811c9dc5` and lane 1 at `0x1f54177e`; then for each byte `h = (h XOR byte) * 16777619 mod 2^32`. As text it is 16 lowercase hex characters, lane 0 then lane 1, which is what `gpu-engine inspect`, `report.json` and `tries.jsonl` print as the definition hash.

## Tensor names and order

A tensor's name is `<op index>.<kind>.<tensor>`. The ops are the `net` layers in order, then the head, counted from 0. Tensors follow op after op, each op's in this order. `in` is the op's input width: `slots` for `embed`, the previous op's output width otherwise. A matrix `[out, in]` is row-major: element `(o, i)` is value `o * in + i`.

| Op                 | Tensors, in order                                                                                                                                          | Output width |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| `embed({ size })`  | `table [rows, size]`, `bias [size]`                                                                                                                        | `size`       |
| `conv({ taps })`   | `kernel [taps, in]`, `bias [in]`                                                                                                                           | `in`         |
| `biScan({ size })` | `forward.gateWeight [size, in]`, `forward.gateBias [size]`, `forward.candidateWeight [size, in]`, `forward.candidateBias [size]`, the same four `backward` | `2 * size`   |
| `dense({ size })`  | `weight [size, in]`, `bias [size]`                                                                                                                         | `size`       |
| `tag` head         | `weight [labels, in]`, `bias [labels]`                                                                                                                     | `labels`     |
| `pooled` head      | `weight [out, 2 * in]`, `bias [out]`; `out` is the label count or `outputs`                                                                                | `out`        |
| `retrieve` head    | `weight [size, 2 * in]`, `bias [size]`                                                                                                                     | `size`       |

`rows` and `slots` come from the feature rows (SPEC.md section 5, Feature rows): `features.shape()` is 13 rows and 2 slots, `features.hash({ buckets, k })` is `buckets` rows and `k` slots, `features.flag({ name })` is 1 row and 1 slot, in list order. `plan(definition)` from `gpu-engine/harness` returns every tensor's name, shape and offset; [layers.md](./layers.md) explains what each one computes.

## Reader errors

| Code                          | When                                                                                                                                                                                                                                                                                                                                                                                                        |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `WEIGHTS_FORMAT_INVALID`      | Wrong magic, a nonzero flag, padding or reserved byte, a length past the end or trailing bytes, invalid UTF-8 or JSON, JSON not in canonical form, a definition that fails a definition-time check other than the budget, a bit width other than 6 or 32, a payload size that does not match the shape, a non-finite or negative scale or float, an int6 level that dequantizes to infinity, or int6 code 0 |
| `WEIGHTS_VERSION_UNSUPPORTED` | The magic matches and the version is not 1                                                                                                                                                                                                                                                                                                                                                                  |
| `WEIGHTS_DEFINITION_MISMATCH` | The stored hash is not the hash of the stored JSON, or the tensor count, a name, a shape or a bit width differs from `plan(definition)`; also when `loadModel` gets a `definition` whose hash is not the file's                                                                                                                                                                                             |

`loadModel` returns these as the error of every `run`; it never throws. [diagnostics.md](./diagnostics.md) has the fix for each.

## Worked example

A model with one flag row, `embed({ size: 2 })` and a two-label tag head, quantized to int6:

```ts
defineModel({
  name: 'tiny',
  input: features.tokens({ max: 4, rows: [features.flag({ name: 'x' })] }),
  net: [layers.embed({ size: 2 })],
  head: heads.tag({ labels: ['a', 'b'] }),
  quant: int6({ qatFrom: 0.5 }),
  budgets: { brotliBytes: 1_000, macsPerToken: 100 },
})
```

Its canonical JSON is 198 bytes and hashes to `8c1022082663699b`:

```text
{"head":{"kind":"tag","labels":["a","b"]},"input":{"kind":"tokens","max":4,"rows":[{"kind":"flag","name":"x"}]},"name":"tiny","net":[{"kind":"embed","size":2}],"quant":{"kind":"int6","qatFrom":0.5}}
```

The plan has 1 row and 1 slot, so four tensors: `0.embed.table [1, 2]`, `0.embed.bias [2]`, `1.tag.weight [2, 2]`, `1.tag.bias [2]`. With the float weights `[0.5, -0.25]`, `[0.1, -0.1]`, `[1, -1, 0.5, 0]` and `[0.2, -0.2]`, the table quantizes to scale `0.5 / 31` and levels `[31, -16]`, stored as the codes 63 and 16: bits `111111` then `000010` from bit 0, so the payload is `3f 04`. The whole file is 372 bytes:

```text
0000  47 50 45 57 01 00 00 00 08 22 10 8c 9b 69 63 26
0010  c6 00 00 00 04 00 00 00 7b 22 68 65 61 64 22 3a
0020  7b 22 6b 69 6e 64 22 3a 22 74 61 67 22 2c 22 6c
0030  61 62 65 6c 73 22 3a 5b 22 61 22 2c 22 62 22 5d
0040  7d 2c 22 69 6e 70 75 74 22 3a 7b 22 6b 69 6e 64
0050  22 3a 22 74 6f 6b 65 6e 73 22 2c 22 6d 61 78 22
0060  3a 34 2c 22 72 6f 77 73 22 3a 5b 7b 22 6b 69 6e
0070  64 22 3a 22 66 6c 61 67 22 2c 22 6e 61 6d 65 22
0080  3a 22 78 22 7d 5d 7d 2c 22 6e 61 6d 65 22 3a 22
0090  74 69 6e 79 22 2c 22 6e 65 74 22 3a 5b 7b 22 6b
00a0  69 6e 64 22 3a 22 65 6d 62 65 64 22 2c 22 73 69
00b0  7a 65 22 3a 32 7d 5d 2c 22 71 75 61 6e 74 22 3a
00c0  7b 22 6b 69 6e 64 22 3a 22 69 6e 74 36 22 2c 22
00d0  71 61 74 46 72 6f 6d 22 3a 30 2e 35 7d 7d 00 00
00e0  0d 00 30 2e 65 6d 62 65 64 2e 74 61 62 6c 65 00
00f0  06 02 00 00 01 00 00 00 02 00 00 00 08 21 84 3c
0100  02 00 00 00 0c 00 30 2e 65 6d 62 65 64 2e 62 69
0110  61 73 00 00 06 01 00 00 02 00 00 00 0d 68 53 3b
0120  02 00 00 00 0c 00 31 2e 74 61 67 2e 77 65 69 67
0130  68 74 00 00 06 02 00 00 02 00 00 00 02 00 00 00
0140  08 21 04 3d 03 00 00 00 0a 00 31 2e 74 61 67 2e
0150  62 69 61 73 06 01 00 00 02 00 00 00 0d 68 d3 3b
0160  02 00 00 00 3f 04 00 00 7f 00 00 00 7f 00 83 00
0170  7f 00 00 00
```

Reading it: bytes 8 to 15 are the hash lanes as little-endian u32 (`0x8c102208`, `0x2663699b`); byte 16 says the JSON is `0xc6` = 198 bytes, so it ends at 222 and pads to 224 (`0xe0`); the first record names `0.embed.table` (13 bytes), pads to `0xf0`, then holds bit width 6, rank 2, dimensions 1 and 2, the scale as f32 and a payload of 2 bytes. The payloads start at `0x164`. A test in this repository (`test/docs.test.ts`) encodes this model and compares the bytes with this dump.

## Writing an exporter

1. Build the definition with gpu-engine's builders, or write the same JSON by hand, and check its plan with `plan(definition)`: it lists every tensor name, shape and offset your trainer must produce.
2. Train with the layer semantics in [layers.md](./layers.md). A layer that computes anything else gives logits the runtime will not reproduce.
3. Quantize each tensor as above, or write bit width 32 for a definition without `quant`.
4. Write the header, the JSON, the records and the payloads as above.
5. Check the file: `decode(bytes)` must accept it, and `forward(plan(definition), dequantize(decode(bytes), plan(definition)), rows, n)` from `gpu-engine/harness` must give the logits your trainer gives for the same feature rows. In a model package with the same model file, `gpu-engine inspect "<text>"` runs a file placed at `weights/<name>.bin` and prints the feature rows and the logits of one input, so you can compare them with your trainer.
