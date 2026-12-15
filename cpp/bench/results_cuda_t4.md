# T4 results with f16 weights (Kaggle), commit 2a6dd25

The summary `scripts/kaggle_gpu.sh` wrote on the third GPU run (the second
was on a stale commit), after the fixes from the
[first run](results_cuda_t4_first_run.md): `--dtype f16`, vectorised host
argmax and log-softmax, and the `specdec_profile` stage. Kaggle T4 (compute
capability 7.5), CUDA 13.0 toolkit. Qwen2.5-0.5B-Instruct drafting for
Qwen2.5-1.5B-Instruct, greedy, 128 new tokens, 4 prompts per task from
`prompts.json`.

What it showed:

- **f16 is the weight type for a T4.** Plain decoding runs at 51-55 tokens/s
  (f32: 35-37), and speculative decoding on top of that reaches 1.82x on
  code, 1.83x on edits, 1.73x on JSON, 1.69x on math and 1.41x on chat. On
  code that is 99 tokens/s, 2.8x plain f32 decoding. Greedy output matches
  f32 for 256 of 256 tokens on both models, and speculative output matched
  plain greedy on every bench prompt.
- **Trees beat chains on chat and math in f16:** tree:4x2x2 gives 1.41x on
  chat (best chain 1.29x) and 1.69x on math (best chain 1.64x). On code,
  edits and JSON, where ~90% of drafts are accepted, an 8-draft chain is
  already close to ideal and stays ahead (1.82x vs 1.65x).
- **Why f16 and not f32 for trees:** a 1.5B target pass over 9 rows costs
  1.28x a 1-row pass in f16 but 1.79x in f32, and 33 rows 2.43x vs 3.38x.
  The T4 has ~65 TFLOPS of f16 tensor-core compute and ~8 TFLOPS of f32, so
  f32 verification stops being memory-bound after a few rows.
- **bf16 is unusable for verification on a T4:** one row costs the same as
  f16, but any pass over 2 or more rows costs 5.1-6.4x (1.5B). The T4 has no
  bfloat16 tensor cores, so cuBLAS runs those matmuls on a slow fallback.
  f16 is now the documented 16-bit type before Ampere, and `load_model`
  warns when bf16 is picked on such a GPU.
- **Host work is no longer a cost:** argmax 0.025 ms and the log-softmax
  normaliser 0.098 ms per 152K-logit row (about 0.44 and 0.8 ms before
  they were vectorised).
- `Cuda.HalfWeightsMatchRoundedCpu` failed on one check: feeding tokens one
  at a time vs as a batch differed by 0.0039 in f16, against a 2e-3 bound
  meant for f32 summation-order noise. In 16 bits a last-bit difference
  between cuBLAS's one-row and many-row kernels can round the next matmul's
  input to the neighbouring 16-bit value, so the honest bound is the
  rounding tolerance itself (a CPU emulation of this over 60 seeds peaks at
  0.010 in f16). The test now uses that bound; see the comment above it.

A re-run on commit e4623a9, with that change, passed all 21 CUDA tests
(worst of 3 seeds: f16 0.012 vs the CPU and 0.0039 one at a time vs
batched, bound 0.03; bf16 0.091 and 5e-7, bound 0.15). Its speedups were
within 2% of the tables below, and no speculative output differed from plain
greedy.

## Tests

CUDA TESTS FAILED.

Failed:
- Cuda.HalfWeightsMatchRoundedCpu

```
  bf16 vs CPU with rounded weights: max |diff| 0.0771443
  bf16 one token at a time vs batched: max |diff| 4.76837e-07
  f16 vs CPU with rounded weights: max |diff| 0.00768393
  f16 one token at a time vs batched: max |diff| 0.00394821
  [draft] CUDA f32 logits max |diff| vs transformers: 8.72612e-05
  [draft] raw: 105.701 tokens/s (f32)
  [draft] code: 109.94 tokens/s (f32)
  [draft] math: 109.902 tokens/s (f32)
  [draft] chat: 110.28 tokens/s (f32)
  [draft] bf16 greedy matches f32 for 256/256 tokens (prefix per prompt), 163.274 tokens/s
  [draft] f16 greedy matches f32 for 256/256 tokens (prefix per prompt), 159.859 tokens/s
  [target] CUDA f32 logits max |diff| vs transformers: 0.000102043
  [target] raw: 39.1026 tokens/s (f32)
  [target] code: 39.0086 tokens/s (f32)
  [target] math: 38.9905 tokens/s (f32)
  [target] chat: 39.0704 tokens/s (f32)
  [target] bf16 greedy matches f32 for 256/256 tokens (prefix per prompt), 65.3329 tokens/s
  [target] f16 greedy matches f32 for 256/256 tokens (prefix per prompt), 63.9199 tokens/s
  raw: alpha 0.476744, 35.3336 tokens/s
  code: alpha 0.925926, 53.968 tokens/s
  math: alpha 0.774194, 47.8515 tokens/s
  chat: alpha 0.455556, 34.0715 tokens/s
  tree vs chain logits max |diff| on the 1.5B target: 3.19481e-05
  tree 4x2x2 raw: 3.04762 tokens/round, 32.9876 tokens/s
  tree 4x2x2 code: 4.92308 tokens/round, 47.6334 tokens/s
  tree 4x2x2 math: 4.26667 tokens/round, 44.5572 tokens/s
  tree 4x2x2 chat: 3.36842 tokens/round, 34.792 tokens/s
  tree 5x3x3 raw: 3.76471 tokens/round, 35.7195 tokens/s
  tree 5x3x3 code: 5.81818 tokens/round, 47.8592 tokens/s
  tree 5x3x3 math: 5.33333 tokens/round, 44.9345 tokens/s
  tree 5x3x3 chat: 4.57143 tokens/round, 38.9691 tokens/s
```

## Profile: one forward pass by number of rows

Milliseconds per pass after a 256-token context; × first = multiple of a 1-token decode step. Flat is ideal (memory-bound); climbing means compute-bound or a slow kernel path.

| Model | dtype | Rows | Chain ms | × first | Chain, last row only, ms | Tree ms | × first |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | f32 | 1 | 10.47 | 1.00 | 9.60 | 10.05 | 0.96 |
| Qwen2.5-0.5B-Instruct | f32 | 2 | 13.00 | 1.24 | 12.87 | 13.38 | 1.28 |
| Qwen2.5-0.5B-Instruct | f32 | 4 | 13.52 | 1.29 | 12.96 | 13.89 | 1.33 |
| Qwen2.5-0.5B-Instruct | f32 | 5 | 19.71 | 1.88 | 16.80 | 20.05 | 1.92 |
| Qwen2.5-0.5B-Instruct | f32 | 9 | 17.27 | 1.65 | 15.36 | 17.52 | 1.67 |
| Qwen2.5-0.5B-Instruct | f32 | 16 | 19.52 | 1.86 | 16.96 | 20.01 | 1.91 |
| Qwen2.5-0.5B-Instruct | f32 | 33 | 34.20 | 3.27 | 27.78 | 34.46 | 3.29 |
| Qwen2.5-0.5B-Instruct | f16 | 1 | 7.70 | 1.00 | 7.69 | 8.47 | 1.10 |
| Qwen2.5-0.5B-Instruct | f16 | 2 | 6.89 | 0.90 | 6.70 | 6.98 | 0.91 |
| Qwen2.5-0.5B-Instruct | f16 | 4 | 7.27 | 0.95 | 7.10 | 7.66 | 1.00 |
| Qwen2.5-0.5B-Instruct | f16 | 5 | 7.65 | 0.99 | 7.37 | 8.12 | 1.05 |
| Qwen2.5-0.5B-Instruct | f16 | 9 | 9.73 | 1.26 | 8.87 | 10.24 | 1.33 |
| Qwen2.5-0.5B-Instruct | f16 | 16 | 12.29 | 1.60 | 10.46 | 12.68 | 1.65 |
| Qwen2.5-0.5B-Instruct | f16 | 33 | 19.34 | 2.51 | 15.87 | 19.72 | 2.56 |
| Qwen2.5-0.5B-Instruct | bf16 | 1 | 9.11 | 1.00 | 6.80 | 7.10 | 0.78 |
| Qwen2.5-0.5B-Instruct | bf16 | 2 | 26.63 | 2.92 | 23.04 | 27.13 | 2.98 |
| Qwen2.5-0.5B-Instruct | bf16 | 4 | 27.79 | 3.05 | 23.79 | 28.31 | 3.11 |
| Qwen2.5-0.5B-Instruct | bf16 | 5 | 28.74 | 3.16 | 24.37 | 29.00 | 3.18 |
| Qwen2.5-0.5B-Instruct | bf16 | 9 | 30.21 | 3.32 | 25.90 | 30.57 | 3.36 |
| Qwen2.5-0.5B-Instruct | bf16 | 16 | 33.45 | 3.67 | 28.10 | 34.18 | 3.75 |
| Qwen2.5-0.5B-Instruct | bf16 | 33 | 42.66 | 4.68 | 35.15 | 42.10 | 4.62 |
| Qwen2.5-1.5B-Instruct | f32 | 1 | 26.82 | 1.00 | 26.66 | 27.23 | 1.02 |
| Qwen2.5-1.5B-Instruct | f32 | 2 | 38.73 | 1.44 | 38.59 | 39.23 | 1.46 |
| Qwen2.5-1.5B-Instruct | f32 | 4 | 41.48 | 1.55 | 40.85 | 42.27 | 1.58 |
| Qwen2.5-1.5B-Instruct | f32 | 5 | 48.61 | 1.81 | 43.29 | 49.05 | 1.83 |
| Qwen2.5-1.5B-Instruct | f32 | 9 | 47.93 | 1.79 | 45.54 | 48.49 | 1.81 |
| Qwen2.5-1.5B-Instruct | f32 | 16 | 51.98 | 1.94 | 48.96 | 53.06 | 1.98 |
| Qwen2.5-1.5B-Instruct | f32 | 33 | 90.65 | 3.38 | 82.25 | 91.75 | 3.42 |
| Qwen2.5-1.5B-Instruct | f16 | 1 | 16.87 | 1.00 | 16.92 | 17.56 | 1.04 |
| Qwen2.5-1.5B-Instruct | f16 | 2 | 17.50 | 1.04 | 17.49 | 17.62 | 1.04 |
| Qwen2.5-1.5B-Instruct | f16 | 4 | 18.38 | 1.09 | 18.78 | 18.93 | 1.12 |
| Qwen2.5-1.5B-Instruct | f16 | 5 | 18.70 | 1.11 | 18.72 | 19.18 | 1.14 |
| Qwen2.5-1.5B-Instruct | f16 | 9 | 21.67 | 1.28 | 21.10 | 22.04 | 1.31 |
| Qwen2.5-1.5B-Instruct | f16 | 16 | 26.37 | 1.56 | 24.92 | 26.43 | 1.57 |
| Qwen2.5-1.5B-Instruct | f16 | 33 | 40.97 | 2.43 | 36.62 | 41.50 | 2.46 |
| Qwen2.5-1.5B-Instruct | bf16 | 1 | 16.68 | 1.00 | 16.64 | 17.32 | 1.04 |
| Qwen2.5-1.5B-Instruct | bf16 | 2 | 84.96 | 5.09 | 76.95 | 85.94 | 5.15 |
| Qwen2.5-1.5B-Instruct | bf16 | 4 | 86.58 | 5.19 | 79.23 | 87.38 | 5.24 |
| Qwen2.5-1.5B-Instruct | bf16 | 5 | 88.45 | 5.30 | 79.30 | 88.63 | 5.31 |
| Qwen2.5-1.5B-Instruct | bf16 | 9 | 90.87 | 5.45 | 82.60 | 91.64 | 5.49 |
| Qwen2.5-1.5B-Instruct | bf16 | 16 | 96.03 | 5.76 | 86.15 | 97.38 | 5.84 |
| Qwen2.5-1.5B-Instruct | bf16 | 33 | 107.39 | 6.44 | 98.60 | 108.66 | 6.51 |

Host work per 151936-logit row: argmax 0.025 ms, log-softmax normaliser 0.098 ms

## Benchmarks: chain vs tree drafting

Draft Qwen2.5-0.5B, target Qwen2.5-1.5B, greedy, 128 new tokens per prompt, prompts from cpp/bench/prompts.json.

### f32 weights

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ (tree: nodes) |
|---|---|---|---|---|---|---|
| chat | baseline | 36.70 | 1.00× | – | 1.00 | – |
| chat | model:4 | 33.51 | 0.91× | 0.51 | 2.98 | 3.90 |
| chat | model:6 | 31.94 | 0.87× | 0.42 | 3.46 | 5.80 |
| chat | model:8 | 30.02 | 0.82× | 0.35 | 3.68 | 7.64 |
| chat | tree:4x1x1 | 31.66 | 0.86× | 0.51 | 2.98 | 3.90 |
| chat | tree:4x2x2 | 33.84 | 0.92× | 0.33 | 3.61 | 7.83 |
| chat | tree:6x2x2 | 30.35 | 0.83× | 0.27 | 4.10 | 11.65 |
| chat | tree:4x3x3 | 33.65 | 0.92× | 0.24 | 3.88 | 11.80 |
| chat | tree:6x4x4 | 32.45 | 0.88× | 0.17 | 4.83 | 23.09 |
| chat | tree:8x4x4 | 25.67 | 0.70× | 0.14 | 5.39 | 30.48 |
| code | baseline | 35.19 | 1.00× | – | 1.00 | – |
| code | model:4 | 47.05 | 1.34× | 0.95 | 4.73 | 3.94 |
| code | model:6 | 50.16 | 1.43× | 0.90 | 6.31 | 5.93 |
| code | model:8 | 55.16 | 1.57× | 0.90 | 8.00 | 7.79 |
| code | tree:4x1x1 | 44.15 | 1.25× | 0.95 | 4.73 | 3.94 |
| code | tree:4x2x2 | 40.89 | 1.16× | 0.49 | 4.87 | 7.91 |
| code | tree:6x2x2 | 43.65 | 1.24× | 0.48 | 6.67 | 11.84 |
| code | tree:4x3x3 | 38.89 | 1.11× | 0.33 | 4.89 | 11.82 |
| code | tree:6x4x4 | 40.99 | 1.16× | 0.25 | 6.84 | 23.67 |
| code | tree:8x4x4 | 37.13 | 1.05× | 0.25 | 8.53 | 30.61 |
| edit | baseline | 35.59 | 1.00× | – | 1.00 | – |
| edit | model:4 | 46.81 | 1.32× | 0.92 | 4.66 | 4.00 |
| edit | model:6 | 50.36 | 1.41× | 0.89 | 6.25 | 5.92 |
| edit | model:8 | 54.98 | 1.54× | 0.85 | 7.70 | 7.86 |
| edit | tree:4x1x1 | 44.01 | 1.24× | 0.92 | 4.66 | 4.00 |
| edit | tree:4x2x2 | 40.56 | 1.14× | 0.47 | 4.78 | 7.98 |
| edit | tree:6x2x2 | 43.13 | 1.21× | 0.47 | 6.57 | 11.83 |
| edit | tree:4x3x3 | 38.51 | 1.08× | 0.32 | 4.85 | 11.93 |
| edit | tree:6x4x4 | 40.42 | 1.14× | 0.24 | 6.72 | 23.66 |
| edit | tree:8x4x4 | 36.06 | 1.01× | 0.23 | 8.28 | 31.39 |
| json | baseline | 34.55 | 1.00× | – | 1.00 | – |
| json | model:4 | 44.06 | 1.28× | 0.90 | 4.56 | 3.96 |
| json | model:6 | 49.23 | 1.42× | 0.90 | 6.42 | 6.00 |
| json | model:8 | 50.32 | 1.46× | 0.83 | 7.62 | 7.94 |
| json | tree:4x1x1 | 41.41 | 1.20× | 0.90 | 4.56 | 3.96 |
| json | tree:4x2x2 | 39.24 | 1.14× | 0.47 | 4.78 | 7.97 |
| json | tree:6x2x2 | 40.76 | 1.18× | 0.45 | 6.42 | 11.93 |
| json | tree:4x3x3 | 37.24 | 1.08× | 0.32 | 4.85 | 11.96 |
| json | tree:6x4x4 | 38.18 | 1.11× | 0.24 | 6.64 | 23.85 |
| json | tree:8x4x4 | 33.01 | 0.96× | 0.22 | 8.14 | 31.91 |
| math | baseline | 36.63 | 1.00× | – | 1.00 | – |
| math | model:4 | 43.40 | 1.18× | 0.76 | 4.00 | 3.95 |
| math | model:6 | 43.77 | 1.19× | 0.67 | 4.97 | 5.95 |
| math | model:8 | 47.38 | 1.29× | 0.65 | 6.10 | 7.82 |
| math | tree:4x1x1 | 40.95 | 1.12× | 0.76 | 4.00 | 3.95 |
| math | tree:4x2x2 | 41.75 | 1.14× | 0.45 | 4.57 | 7.86 |
| math | tree:6x2x2 | 41.29 | 1.13× | 0.40 | 5.75 | 11.82 |
| math | tree:4x3x3 | 40.11 | 1.09× | 0.31 | 4.70 | 11.78 |
| math | tree:6x4x4 | 40.21 | 1.10× | 0.22 | 6.10 | 23.19 |
| math | tree:8x4x4 | 36.17 | 0.99× | 0.22 | 7.88 | 31.20 |

### f16 weights

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ (tree: nodes) |
|---|---|---|---|---|---|---|
| chat | baseline | 51.31 | 1.00× | – | 1.00 | – |
| chat | model:4 | 66.26 | 1.29× | 0.51 | 2.98 | 3.90 |
| chat | model:6 | 59.00 | 1.15× | 0.42 | 3.46 | 5.80 |
| chat | model:8 | 51.39 | 1.00× | 0.35 | 3.68 | 7.64 |
| chat | tree:4x1x1 | 63.13 | 1.23× | 0.51 | 2.98 | 3.90 |
| chat | tree:4x2x2 | 72.13 | 1.41× | 0.33 | 3.61 | 7.83 |
| chat | tree:6x2x2 | 62.19 | 1.21× | 0.27 | 4.10 | 11.65 |
| chat | tree:4x3x3 | 72.01 | 1.40× | 0.24 | 3.88 | 11.80 |
| chat | tree:6x4x4 | 60.26 | 1.17× | 0.17 | 4.83 | 23.09 |
| chat | tree:8x4x4 | 54.04 | 1.05× | 0.14 | 5.39 | 30.48 |
| code | baseline | 54.59 | 1.00× | – | 1.00 | – |
| code | model:4 | 95.77 | 1.75× | 0.95 | 4.73 | 3.94 |
| code | model:6 | 96.13 | 1.76× | 0.90 | 6.31 | 5.93 |
| code | model:8 | 99.11 | 1.82× | 0.90 | 8.00 | 7.79 |
| code | tree:4x1x1 | 90.19 | 1.65× | 0.95 | 4.73 | 3.94 |
| code | tree:4x2x2 | 87.81 | 1.61× | 0.49 | 4.87 | 7.91 |
| code | tree:6x2x2 | 89.42 | 1.64× | 0.48 | 6.67 | 11.84 |
| code | tree:4x3x3 | 82.33 | 1.51× | 0.33 | 4.89 | 11.82 |
| code | tree:6x4x4 | 75.09 | 1.38× | 0.25 | 6.84 | 23.67 |
| code | tree:8x4x4 | 75.48 | 1.38× | 0.25 | 8.53 | 30.61 |
| edit | baseline | 53.82 | 1.00× | – | 1.00 | – |
| edit | model:4 | 95.85 | 1.78× | 0.92 | 4.66 | 4.00 |
| edit | model:6 | 96.83 | 1.80× | 0.89 | 6.25 | 5.92 |
| edit | model:8 | 98.67 | 1.83× | 0.85 | 7.70 | 7.86 |
| edit | tree:4x1x1 | 90.89 | 1.69× | 0.92 | 4.66 | 4.00 |
| edit | tree:4x2x2 | 88.23 | 1.64× | 0.47 | 4.78 | 7.98 |
| edit | tree:6x2x2 | 89.84 | 1.67× | 0.47 | 6.57 | 11.83 |
| edit | tree:4x3x3 | 83.19 | 1.55× | 0.32 | 4.85 | 11.93 |
| edit | tree:6x4x4 | 75.95 | 1.41× | 0.24 | 6.72 | 23.66 |
| edit | tree:8x4x4 | 75.80 | 1.41× | 0.23 | 8.28 | 31.39 |
| json | baseline | 54.98 | 1.00× | – | 1.00 | – |
| json | model:4 | 90.65 | 1.65× | 0.90 | 4.56 | 3.96 |
| json | model:6 | 95.14 | 1.73× | 0.90 | 6.42 | 6.00 |
| json | model:8 | 90.74 | 1.65× | 0.83 | 7.62 | 7.94 |
| json | tree:4x1x1 | 85.50 | 1.56× | 0.90 | 4.56 | 3.96 |
| json | tree:4x2x2 | 84.67 | 1.54× | 0.47 | 4.78 | 7.97 |
| json | tree:6x2x2 | 84.13 | 1.53× | 0.45 | 6.42 | 11.93 |
| json | tree:4x3x3 | 79.42 | 1.44× | 0.32 | 4.85 | 11.96 |
| json | tree:6x4x4 | 70.84 | 1.29× | 0.24 | 6.64 | 23.85 |
| json | tree:8x4x4 | 67.29 | 1.22× | 0.22 | 8.14 | 31.91 |
| math | baseline | 53.27 | 1.00× | – | 1.00 | – |
| math | model:4 | 87.63 | 1.64× | 0.76 | 4.00 | 3.95 |
| math | model:6 | 82.39 | 1.55× | 0.67 | 4.97 | 5.95 |
| math | model:8 | 82.60 | 1.55× | 0.65 | 6.10 | 7.82 |
| math | tree:4x1x1 | 83.22 | 1.56× | 0.76 | 4.00 | 3.95 |
| math | tree:4x2x2 | 90.07 | 1.69× | 0.45 | 4.57 | 7.86 |
| math | tree:6x2x2 | 84.94 | 1.59× | 0.40 | 5.75 | 11.82 |
| math | tree:4x3x3 | 86.11 | 1.62× | 0.31 | 4.70 | 11.78 |
| math | tree:6x4x4 | 74.59 | 1.40× | 0.22 | 6.10 | 23.19 |
| math | tree:8x4x4 | 75.40 | 1.42× | 0.22 | 7.88 | 31.20 |
