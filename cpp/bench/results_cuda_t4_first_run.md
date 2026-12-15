# First GPU run: Tesla T4 (Kaggle), commit c063aa2

The summary `scripts/kaggle_gpu.sh` wrote on the first run of the CUDA
backend on a GPU: a Kaggle T4 (compute capability 7.5), CUDA 13.0 toolkit.
Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct, greedy, 128 new
tokens, 4 prompts per task from `prompts.json`.

What it showed, and what changed after it:

- Every f32 test passed: logits match transformers to 1e-4, greedy and
  speculative output equal the reference, tree logits equal chain logits.
- `Cuda.Bf16WeightsAreClose` failed because its bound was wrong: a CPU
  emulation of the bf16 path puts a correct implementation at ~0.16 from
  f32 on that tiny model, and the test allowed 0.1. It is replaced by
  `Cuda.HalfWeightsMatchRoundedCpu`, which compares against a CPU model
  with the same rounded weights.
- bf16 decoding was fast (1 row per pass) but speculative decoding in bf16
  ran at 0.3 to 0.8x: the T4 has tensor cores for float16, not bfloat16,
  so cuBLAS runs multi-row bf16 matmuls (verification) on a slow path.
  Added `--dtype f16`, the 16-bit type to use before Ampere.
- Trees lost to chains. Two likely causes: the T4 has only ~8 TFLOPS of
  float32 (no TF32), so f32 passes over 20-30 rows probably stop being
  memory-bound; and the host spent ~0.4 ms per argmax and ~0.8 ms per
  log-softmax over 152K logits (measured on a similar 2.3 GHz Xeon), for
  every row of every tree level. Both host routines are now vectorised
  (0.02 ms and 0.07 ms), and `specdec_profile` measures the per-pass cost
  by row count on the next run, to confirm or rule out the first cause.

## Tests

CUDA TESTS FAILED.

Failed:
- Cuda.Bf16WeightsAreClose

```
  [draft] CUDA f32 logits max |diff| vs transformers: 8.72612e-05
  [draft] raw: 98.6432 tokens/s (f32)
  [draft] code: 103.296 tokens/s (f32)
  [draft] math: 103.732 tokens/s (f32)
  [draft] chat: 104.291 tokens/s (f32)
  [draft] bf16 greedy matches f32 for 256/256 tokens (prefix per prompt)
  [target] CUDA f32 logits max |diff| vs transformers: 0.000102043
  [target] raw: 38.1526 tokens/s (f32)
  [target] code: 38.0084 tokens/s (f32)
  [target] math: 37.9465 tokens/s (f32)
  [target] chat: 38.0401 tokens/s (f32)
  [target] bf16 greedy matches f32 for 256/256 tokens (prefix per prompt)
  raw: alpha 0.476744, 34.206 tokens/s
  code: alpha 0.925926, 51.9537 tokens/s
  math: alpha 0.774194, 45.9761 tokens/s
  chat: alpha 0.455556, 32.6482 tokens/s
  tree vs chain logits max |diff| on the 1.5B target: 3.19481e-05
  tree 4x2x2 raw: 3.19048 tokens/round, 27.8724 tokens/s
  tree 4x2x2 code: 5 tokens/round, 41.766 tokens/s
  tree 4x2x2 math: 4.53333 tokens/round, 36.9683 tokens/s
  tree 4x2x2 chat: 3.47368 tokens/round, 30.0256 tokens/s
  tree 5x3x3 raw: 3.94118 tokens/round, 27.4442 tokens/s
  tree 5x3x3 code: 6 tokens/round, 38.552 tokens/s
  tree 5x3x3 math: 5.66667 tokens/round, 35.4455 tokens/s
  tree 5x3x3 chat: 4.71429 tokens/round, 31.6132 tokens/s
```

## Benchmarks: chain vs tree drafting

Draft Qwen2.5-0.5B, target Qwen2.5-1.5B, greedy, 128 new tokens per prompt, prompts from cpp/bench/prompts.json.

### f32 weights

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ (tree: nodes) |
|---|---|---|---|---|---|---|
| chat | baseline | 36.03 | 1.00× | – | 1.00 | – |
| chat | model:4 | 32.17 | 0.89× | 0.51 | 2.98 | 3.90 |
| chat | model:6 | 30.51 | 0.85× | 0.42 | 3.46 | 5.80 |
| chat | model:8 | 28.65 | 0.80× | 0.35 | 3.68 | 7.64 |
| chat | tree:4x1x1 | 29.15 | 0.81× | 0.50 | 2.99 | 4.00 |
| chat | tree:4x2x2 | 30.54 | 0.85× | 0.33 | 3.65 | 8.00 |
| chat | tree:6x2x2 | 26.85 | 0.75× | 0.27 | 4.18 | 12.00 |
| chat | tree:4x3x3 | 30.53 | 0.85× | 0.24 | 3.92 | 12.00 |
| chat | tree:6x4x4 | 26.78 | 0.74× | 0.16 | 4.93 | 24.00 |
| chat | tree:8x4x4 | 21.31 | 0.59× | 0.14 | 5.51 | 32.00 |
| code | baseline | 34.43 | 1.00× | – | 1.00 | – |
| code | model:4 | 44.87 | 1.30× | 0.95 | 4.73 | 3.94 |
| code | model:6 | 47.51 | 1.38× | 0.90 | 6.31 | 5.93 |
| code | model:8 | 52.32 | 1.52× | 0.90 | 8.00 | 7.79 |
| code | tree:4x1x1 | 40.57 | 1.18× | 0.94 | 4.78 | 4.00 |
| code | tree:4x2x2 | 36.78 | 1.07× | 0.49 | 4.92 | 8.00 |
| code | tree:6x2x2 | 38.57 | 1.12× | 0.48 | 6.75 | 12.00 |
| code | tree:4x3x3 | 34.77 | 1.01× | 0.33 | 4.94 | 12.00 |
| code | tree:6x4x4 | 34.21 | 0.99× | 0.25 | 6.92 | 24.00 |
| code | tree:8x4x4 | 30.45 | 0.88× | 0.24 | 8.76 | 32.00 |
| edit | baseline | 34.97 | 1.00× | – | 1.00 | – |
| edit | model:4 | 44.71 | 1.28× | 0.92 | 4.66 | 4.00 |
| edit | model:6 | 47.63 | 1.36× | 0.89 | 6.25 | 5.92 |
| edit | model:8 | 52.08 | 1.49× | 0.85 | 7.70 | 7.86 |
| edit | tree:4x1x1 | 40.99 | 1.17× | 0.92 | 4.66 | 4.00 |
| edit | tree:4x2x2 | 36.93 | 1.06× | 0.47 | 4.79 | 8.00 |
| edit | tree:6x2x2 | 38.32 | 1.10× | 0.47 | 6.65 | 12.00 |
| edit | tree:4x3x3 | 34.74 | 0.99× | 0.32 | 4.88 | 12.00 |
| edit | tree:6x4x4 | 33.93 | 0.97× | 0.24 | 6.81 | 24.00 |
| edit | tree:8x4x4 | 30.29 | 0.87× | 0.23 | 8.43 | 32.00 |
| json | baseline | 33.89 | 1.00× | – | 1.00 | – |
| json | model:4 | 42.23 | 1.25× | 0.90 | 4.56 | 3.96 |
| json | model:6 | 46.78 | 1.38× | 0.90 | 6.42 | 6.00 |
| json | model:8 | 47.90 | 1.41× | 0.83 | 7.62 | 7.94 |
| json | tree:4x1x1 | 38.44 | 1.13× | 0.90 | 4.60 | 4.00 |
| json | tree:4x2x2 | 35.67 | 1.05× | 0.47 | 4.79 | 8.00 |
| json | tree:6x2x2 | 36.34 | 1.07× | 0.45 | 6.45 | 12.00 |
| json | tree:4x3x3 | 33.52 | 0.99× | 0.32 | 4.86 | 12.00 |
| json | tree:6x4x4 | 32.52 | 0.96× | 0.24 | 6.68 | 24.00 |
| json | tree:8x4x4 | 27.92 | 0.82× | 0.22 | 8.16 | 32.00 |
| math | baseline | 35.87 | 1.00× | – | 1.00 | – |
| math | model:4 | 41.46 | 1.16× | 0.76 | 4.00 | 3.95 |
| math | model:6 | 41.67 | 1.16× | 0.67 | 4.97 | 5.95 |
| math | model:8 | 45.09 | 1.26× | 0.65 | 6.10 | 7.82 |
| math | tree:4x1x1 | 37.96 | 1.06× | 0.76 | 4.05 | 4.00 |
| math | tree:4x2x2 | 37.78 | 1.05× | 0.46 | 4.64 | 8.00 |
| math | tree:6x2x2 | 36.92 | 1.03× | 0.40 | 5.84 | 12.00 |
| math | tree:4x3x3 | 36.28 | 1.01× | 0.31 | 4.77 | 12.00 |
| math | tree:6x4x4 | 33.47 | 0.93× | 0.22 | 6.30 | 24.00 |
| math | tree:8x4x4 | 30.35 | 0.85× | 0.22 | 8.08 | 32.00 |

### bf16 weights

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ (tree: nodes) |
|---|---|---|---|---|---|---|
| chat | baseline | 54.55 | 1.00× | – | 1.00 | – |
| chat | model:4 | 24.05 | 0.44× | 0.52 | 3.03 | 3.93 | ⚠ 4 differ
| chat | model:6 | 25.99 | 0.48× | 0.45 | 3.61 | 5.82 | ⚠ 4 differ
| chat | model:8 | 24.85 | 0.46× | 0.36 | 3.76 | 7.74 | ⚠ 4 differ
| chat | tree:4x1x1 | 21.69 | 0.40× | 0.52 | 3.08 | 4.00 | ⚠ 4 differ
| chat | tree:4x2x2 | 17.09 | 0.31× | 0.34 | 3.75 | 8.00 | ⚠ 4 differ
| chat | tree:6x2x2 | 15.69 | 0.29× | 0.29 | 4.50 | 12.00 | ⚠ 4 differ
| chat | tree:4x3x3 | 17.95 | 0.33× | 0.26 | 4.07 | 12.00 | ⚠ 4 differ
| chat | tree:6x4x4 | 16.51 | 0.30× | 0.17 | 5.12 | 24.00 | ⚠ 4 differ
| chat | tree:8x4x4 | 14.66 | 0.27× | 0.15 | 5.68 | 32.00 | ⚠ 4 differ
| code | baseline | 51.54 | 1.00× | – | 1.00 | – |
| code | model:4 | 31.85 | 0.62× | 0.95 | 4.73 | 3.94 |
| code | model:6 | 37.59 | 0.73× | 0.90 | 6.31 | 5.93 |
| code | model:8 | 42.92 | 0.83× | 0.90 | 8.00 | 7.79 |
| code | tree:4x1x1 | 30.28 | 0.59× | 0.94 | 4.78 | 4.00 |
| code | tree:4x2x2 | 21.17 | 0.41× | 0.49 | 4.92 | 8.00 |
| code | tree:6x2x2 | 22.05 | 0.43× | 0.48 | 6.75 | 12.00 |
| code | tree:4x3x3 | 20.75 | 0.40× | 0.33 | 4.94 | 12.00 |
| code | tree:6x4x4 | 20.99 | 0.41× | 0.25 | 6.92 | 24.00 |
| code | tree:8x4x4 | 20.88 | 0.41× | 0.24 | 8.76 | 32.00 |
| edit | baseline | 52.06 | 1.00× | – | 1.00 | – |
| edit | model:4 | 31.67 | 0.59× | 0.90 | 4.62 | 4.00 | ⚠ 1 differ
| edit | model:6 | 37.11 | 0.69× | 0.86 | 6.12 | 5.92 | ⚠ 1 differ
| edit | model:8 | 42.50 | 0.80× | 0.84 | 7.60 | 7.87 | ⚠ 1 differ
| edit | tree:4x1x1 | 30.37 | 0.57× | 0.90 | 4.62 | 4.00 | ⚠ 1 differ
| edit | tree:4x2x2 | 20.76 | 0.39× | 0.47 | 4.75 | 8.00 | ⚠ 1 differ
| edit | tree:6x2x2 | 21.47 | 0.40× | 0.46 | 6.52 | 12.00 | ⚠ 1 differ
| edit | tree:4x3x3 | 20.44 | 0.38× | 0.32 | 4.85 | 12.00 | ⚠ 1 differ
| edit | tree:6x4x4 | 20.30 | 0.38× | 0.24 | 6.80 | 24.00 | ⚠ 1 differ
| edit | tree:8x4x4 | 20.73 | 0.39× | 0.23 | 8.51 | 32.00 | ⚠ 1 differ
| json | baseline | 49.99 | 1.00× | – | 1.00 | – |
| json | model:4 | 30.34 | 0.61× | 0.90 | 4.56 | 3.96 |
| json | model:6 | 37.41 | 0.75× | 0.90 | 6.42 | 6.00 |
| json | model:8 | 39.76 | 0.80× | 0.83 | 7.62 | 7.94 |
| json | tree:4x1x1 | 28.71 | 0.57× | 0.90 | 4.60 | 4.00 |
| json | tree:4x2x2 | 20.56 | 0.41× | 0.47 | 4.79 | 8.00 |
| json | tree:6x2x2 | 20.84 | 0.42× | 0.45 | 6.45 | 12.00 |
| json | tree:4x3x3 | 20.17 | 0.40× | 0.32 | 4.86 | 12.00 |
| json | tree:6x4x4 | 19.75 | 0.40× | 0.24 | 6.68 | 24.00 |
| json | tree:8x4x4 | 19.03 | 0.38× | 0.22 | 8.16 | 32.00 |
| math | baseline | 54.10 | 1.00× | – | 1.00 | – |
| math | model:4 | 29.63 | 0.55× | 0.74 | 3.94 | 3.95 |
| math | model:6 | 32.08 | 0.59× | 0.63 | 4.74 | 5.93 |
| math | model:8 | 35.73 | 0.66× | 0.61 | 5.75 | 7.82 |
| math | tree:4x1x1 | 27.48 | 0.51× | 0.75 | 3.99 | 4.00 |
| math | tree:4x2x2 | 21.03 | 0.39× | 0.46 | 4.64 | 8.00 |
| math | tree:6x2x2 | 19.88 | 0.37× | 0.40 | 5.75 | 12.00 |
| math | tree:4x3x3 | 20.55 | 0.38× | 0.31 | 4.73 | 12.00 |
| math | tree:6x4x4 | 19.31 | 0.36× | 0.22 | 6.17 | 24.00 |
| math | tree:8x4x4 | 20.10 | 0.37× | 0.22 | 7.95 | 32.00 |

Some runs differ from the baseline output (see bench_cuda_bf16.log). In f32 that is a bug; in bf16 it can be a near-tie.
