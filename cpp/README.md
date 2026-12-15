# C++ engine

The inference engine: a Qwen2 forward pass on the CPU (float32, SIMD plus
BLAS) and on NVIDIA GPUs (CUDA and cuBLAS; f32, f16 or bf16 weights), a paged KV
cache, the speculative decoding loop with several drafters, and tree drafting.
The Python code in [`../python`](../python) is the reference it is tested
against. Benchmark results are in the [top-level README](../README.md#results).

## Build

You need CMake 3.20 or newer and a C++20 compiler (the Xcode command-line
tools on a Mac).

```bash
cd cpp
cmake -S . -B build              # Release build by default
cmake --build build -j
ctest --test-dir build           # unit tests, a few seconds, no downloads
```

| CMake option | Default | Effect |
|---|---|---|
| `SPECDEC_USE_BLAS` | `ON` | Use Accelerate (macOS) or OpenBLAS (Linux, `apt install libopenblas-dev`) for matrix multiplies of 16 rows or more. |
| `SPECDEC_NATIVE` | `ON` | Compile for this machine's CPU (`-march=native` / `-mcpu=native`). |
| `SPECDEC_BUILD_TESTS` | `ON` | Build the GoogleTest suite. An installed GoogleTest is used if there is one (`brew install googletest`, `apt install libgtest-dev`), otherwise CMake downloads it. |
| `SPECDEC_CUDA` | `OFF` | Build the CUDA backend (needs the CUDA toolkit). |
| `SPECDEC_WERROR` | `OFF` | Treat compiler warnings as errors (CI turns this on). |

`SPECDEC_THREADS=N` sets the number of CPU threads at run time.

## Tests

`ctest` runs the unit tests: kernels against naive implementations, a tiny
random-weight model (batched against one-at-a-time, rollback, trees), the
acceptance rules (including chi-square tests that rejection sampling
reproduces the target distribution), the drafters, and the loops against plain
decoding.

The reference tests load the real models and compare against
`python/reference_data/`, which `python/scripts/save_reference.py` wrote with
transformers in float32:

```bash
scripts/download_models.sh                 # ~4 GB into ~/models
./build/specdec_tests                      # or SPECDEC_MODELS_DIR=/path ./build/specdec_tests
```

For the 0.5B draft and the 1.5B target they check:

- the hidden state after every layer for "The capital of France is", so a bug
  points straight at the first layer that goes wrong;
- the full logits, and the last-position logits for all 4 reference prompts;
- the target's top-5 logits at each of the first 16 generated steps;
- 64 greedy tokens per prompt, generated with the KV cache, equal to
  transformers' output token for token;
- speculative greedy decoding (chain and tree) reproducing that output, with
  the same number of drafts accepted in every round as the Python loop.

Without the models these tests skip themselves.

## Tools

The engine works on token ids. `../python/scripts/tokenize_prompt.py` turns
text into ids (applying the chat template) and `--decode` turns ids back into
text; it needs `pip install transformers`.

```bash
ids=$(python ../python/scripts/tokenize_prompt.py "Write a haiku about caches.")

# plain greedy decoding, with load, prefill and decode timings on stderr
./build/specdec_generate --model ~/models/Qwen2.5-1.5B-Instruct --ids "$ids" --max-new 48 \
  | xargs python ../python/scripts/tokenize_prompt.py --decode

# speculative decoding, compared against the target alone
./build/specdec_speculative --draft ~/models/Qwen2.5-0.5B-Instruct \
    --target ~/models/Qwen2.5-1.5B-Instruct --ids "$ids" --gamma 4 --max-new 128 --baseline
# add --temperature 0.8 --seed 1 for rejection sampling
```

`specdec_bench` runs every configuration greedily on every prompt in
`bench/prompts.json` (written by `python/scripts/make_bench_prompts.py`),
checks each output against plain greedy decoding, prints a summary table per
task and writes every run to `--out` as JSON:

```bash
./build/specdec_bench --draft ~/models/Qwen2.5-0.5B-Instruct \
    --target ~/models/Qwen2.5-1.5B-Instruct --prompts bench/prompts.json \
    --configs baseline,model:4,ngram:4,combined:4,adaptive-stop,tree:4x2x2 \
    --out results.json [--tasks code,json] [--max-new 128]
```

| Config | Drafting |
|---|---|
| `baseline` | None: plain greedy decoding with the target. Must come first; speedups are relative to it. |
| `model:N` | Draft model, γ = N. |
| `ngram:N` | N-gram lookup, γ = N. |
| `combined:N` | N-gram lookup when it finds a match, else the draft model. |
| `stop:N` | Draft model that stops a round once it is less than 40% sure of its token, γ ≤ N. |
| `adaptive` | Draft model, γ chosen each round by `AdaptiveGamma`. |
| `adaptive-stop` | Both of the above. |
| `tree:DxWxB` | Token tree: depth D, W nodes kept per level, top B children per frontier node. |

N defaults to 4 (8 for `stop`) and the tree shape to 5x2x2. The results behind
the top-level README are in `bench/results_cpu_step{5,6,7}.{md,json}`.

## Running on a GPU

The CUDA backend (`src/cuda/cuda_model.cu`) has the same `Model` interface,
tree attention included, so the speculative loop and tree drafting run on it
unchanged. On a Kaggle T4 it passes every f32 test (logits match
transformers to 1e-4; greedy, speculative and tree output equal the
reference), and with f16 weights speculative decoding runs 1.7 to 1.8x faster
than plain f16 decoding on code, edits, JSON and math, and 1.4x on chat, where
trees beat chains. Results:
[`bench/results_cuda_t4.md`](bench/results_cuda_t4.md) (f16, with a per-pass
profile by row count) and
[`bench/results_cuda_t4_first_run.md`](bench/results_cuda_t4_first_run.md)
(the first run, and what changed because of it).

Which weight type to use:

| GPU | Exactness tests | Faster, half the memory |
|---|---|---|
| T4, V100 (before Ampere) | `--dtype f32` | `--dtype f16` (bf16 has no tensor cores here: passes over 2+ rows cost 5-6x a 1-row pass, so the tools warn) |
| A100, A10, L4, RTX 30xx/40xx, H100 | `--dtype f32` | `--dtype bf16` or `f16` |

### One-shot run on Kaggle (free)

`scripts/kaggle_gpu.sh` does the whole GPU batch in one go: it builds for the
GPU it finds, downloads the models, runs every CUDA test, profiles one forward
pass by number of rows (`specdec_profile`, all three weight types), then
benchmarks chain vs tree drafting in f32 and the fast 16-bit type for that
GPU (f16 on a T4). In a Kaggle notebook, under Settings
pick **Accelerator: GPU T4 x2** and turn **Internet** on, then run one cell:

```bash
!git clone --depth 1 https://github.com/Rishi-S20/Speculative-Decoding-Engine
!bash Speculative-Decoding-Engine/cpp/scripts/kaggle_gpu.sh
```

It takes roughly 30 to 45 minutes. Results go to
`/kaggle/working/gpu_results/` (also packed as `gpu_results.tar.gz`), with
`summary.md` holding everything at a glance: the test verdict and any
failures, the numbers the tests print, the per-pass profile, and one
chain-vs-tree table per dtype. The rest is the raw material:
`tests_cuda.log` / `.xml`, `profile.md`, `bench_cuda_*.json`, build and run
logs, `nvidia-smi.txt`. Avoid Kaggle's P100 option if you can: cuBLAS has no
bf16 matmul there, so bf16 tests skip. The script also runs on any other
Linux machine with an NVIDIA GPU; see its header for the knobs (`DTYPES`,
`CONFIGS`, `MAX_NEW`, `PROFILE_ROWS`, `SKIP_TESTS`, `SKIP_PROFILE`,
`SKIP_BENCH`).

### By hand

Any NVIDIA card from the T4 up works. A 24 GB card (RTX 4090, L4, A10) fits
the 7B target in bf16. On RunPod, Lambda, Vast.ai or Colab, pick an image with
the CUDA toolkit (any `*-devel` CUDA 12 image), then:

```bash
git clone https://github.com/Rishi-S20/Speculative-Decoding-Engine && cd Speculative-Decoding-Engine/cpp
apt-get update && apt-get install -y cmake libopenblas-dev     # if missing
cmake -S . -B build -DSPECDEC_CUDA=ON          # add -DCMAKE_CUDA_ARCHITECTURES=75 (T4), 89 (4090/L4) or 86 (A10/3090) to build faster
cmake --build build -j
scripts/download_models.sh                                   # 0.5B + 1.5B
./build/specdec_tests --gtest_filter='Cuda*'                 # GPU vs CPU and vs transformers
```

The `Cuda*` tests check, in order: the GPU matches the CPU on a tiny random
model (logits and every layer), batched equals one-at-a-time and rollback
works, long sequences and chunked attention, cache growth, 16-bit weights
match a CPU model with the same rounded weights (and give the same rows fed
one at a time or batched), the real models match transformers (f32) and
generate the same 64
greedy tokens, and speculative greedy on the GPU equals the reference. Then
the tree tests: `Cuda/TreeBackend.*` runs the same tree checks as the CPU
(`test_tree_backends.cpp`: every node's logits, keeping a path, growing a
tree, a random feed/tree/rollback walk, tree speculative output equal to
greedy), each against a fresh CPU model, and `Cuda.Qwen*Tree*` /
`Cuda.TreeSpeculative*` repeat that on the real models. If something fails,
the earliest failing test points at the problem, and `Cuda.TinyModelMatchesCpu`
reports the first layer that differs.

Then measure:

```bash
ids=$(python3 ../python/scripts/tokenize_prompt.py "Write a quicksort in C.")   # needs `pip install transformers`
./build/specdec_speculative --device cuda --dtype f32 \
    --draft ~/models/Qwen2.5-0.5B-Instruct --target ~/models/Qwen2.5-1.5B-Instruct \
    --ids "$ids" --gamma 4 --max-new 256 --baseline

# the 7B target (~15 GB in bf16):
scripts/download_models.sh ~/models Qwen2.5-7B-Instruct
./build/specdec_speculative --device cuda --dtype bf16 \
    --draft ~/models/Qwen2.5-0.5B-Instruct --target ~/models/Qwen2.5-7B-Instruct \
    --ids "$ids" --gamma 4 --max-new 256 --baseline

# cost of one pass by number of rows, per weight type:
./build/specdec_profile --models ~/models/Qwen2.5-0.5B-Instruct,~/models/Qwen2.5-1.5B-Instruct \
    --device cuda --dtypes f32,f16,bf16

# chain vs tree drafting over the benchmark prompts (what kaggle_gpu.sh runs):
./build/specdec_bench --device cuda --dtype f32 \
    --draft ~/models/Qwen2.5-0.5B-Instruct --target ~/models/Qwen2.5-1.5B-Instruct \
    --prompts bench/prompts.json --configs baseline,model:4,tree:4x1x1,tree:4x2x2,tree:6x4x4
```

Notes:

- `--dtype f32` keeps the exactness tests meaningful. `bf16` and `f16` round
  weights and matmul inputs, so greedy output drifts from the f32 reference
  after a while, because near-ties between the top two logits can flip.
  Speculative greedy still equals plain greedy at the same dtype, apart from
  near-ties where a batched pass and a 1-row pass round differently (the
  first T4 run saw this on 4 chat prompts and 1 edit prompt in bf16; the f16
  run saw it on none).
- Qwen2.5-7B pads its vocabulary to 152064 rows and the 0.5B to 151936. They
  share a tokenizer, and the verifier treats tokens the draft can't produce as
  q = 0.
- This first version aims to be correct, not fast. Attention is a simple
  one-block-per-(token, head) kernel, and decode launches about 10 small
  kernels per layer. Tree attention is the same kernel reading a different
  list of cache rows (the pre-tree prefix plus the node's ancestors), so a
  tree costs no more per row than a chain. Fusing kernels and computing
  argmax / top-k on the GPU (instead of copying 600 KB logit rows back) are
  the next steps, guided by `specdec_profile`.

## Code tour

Read in this order:

| File | What |
|---|---|
| `include/specdec/model.h` | The `Model` interface every backend implements. `forward(tokens, num_logits)` takes several new tokens at once (so γ drafts are verified in one pass), `truncate_cache(len)` forgets rejected drafts, and the optional tree API scores a token tree in one pass. |
| `src/cpu_model.cpp` | The Qwen2 forward pass: embeddings, then per layer RMSNorm, fused q/k/v projection, RoPE, grouped-query attention over the KV cache, output projection, residual, RMSNorm, SwiGLU MLP, residual; then the final norm and the (tied) lm_head. |
| `src/ops_cpu.cpp` | The CPU kernels: `linear` (a threaded SIMD loop that reads each weight row once for up to 4 tokens, or BLAS for 16 rows or more), `rmsnorm`, `rope`, `swiglu`, causal and tree `attention`, `softmax`, `argmax`. |
| `src/kv_cache.cpp` | The paged KV cache: block pool, block table, free list. |
| `src/token_tree.cpp` | Tree bookkeeping shared by both backends: node positions, which cache rows each node attends to, path checks. |
| `src/cuda/cuda_model.cu` | The same forward pass on the GPU: cuBLAS `GemmEx` for the matmuls (f32, or f16/bf16 weights with f32 accumulation) and small kernels for the rest. |
| `src/load.cpp` | `load_model(dir, "cpu" or "cuda", "f32", "f16" or "bf16")`. |
| `src/speculative.cpp` | The speculative loop: draft, one target pass over γ+1 positions, accept or reject, roll back. |
| `src/verify.cpp` | `verify_greedy` and `verify_sample`, ported from `python/specdec/speculative.py`. |
| `src/drafter.cpp`, `src/ngram_drafter.cpp` | The `Drafter` interface, `ModelDrafter` (a small model with its own KV cache and optional early stop), `NgramDrafter` and `CombinedDrafter`. |
| `src/gamma_policy.cpp` | `AdaptiveGamma`: picks γ each round to maximise expected tokens per second. |
| `src/tree_speculative.cpp` | `TreeDrafter` (builds a token tree with the draft model), `verify_tree_greedy` and the tree speculative loop. |
| `src/cached_sequence.cpp` | Keeps a model's KV cache in step with a growing and shrinking sequence: keeps the common prefix, truncates the rest, feeds only new tokens. |
| `src/generate.cpp` | Plain greedy and sampling decoding: the baselines the speculative loops must reproduce. |
| `src/sampling.cpp` | Softmax with temperature (in double) and a seeded RNG that gives the same numbers on macOS and Linux. |
| `src/safetensors.cpp`, `src/json.cpp`, `src/config.cpp` | Memory-mapped `.safetensors` loading (BF16/F16 converted exactly to float32), a small JSON parser, and `config.json` parsing. |
| `src/thread_pool.cpp` | A persistent worker pool with `parallel_for`. |
| `tools/` | `specdec_generate`, `specdec_speculative`, `specdec_bench`. |
| `tests/` | Unit tests on tiny random models, real-model tests against the Python reference (`test_reference.cpp`) and the CUDA tests (`test_cuda.cpp`, `test_tree_backends.cpp`). |

## Design notes

- **Multi-token forward.** `forward()` gives new token *i* position
  `cache_len() + i` and a causal mask over the cache, so feeding 5 tokens at
  once gives the same logits as feeding them one by one
  (`TinyModel.BatchedEqualsOneAtATime`). That is what lets the target verify
  γ drafts in one pass.
- **Paged KV cache and rollback.** The CPU model stores keys and values in
  16-token blocks from a pool, found through a block table, the vLLM
  PagedAttention layout with a single sequence. `truncate_cache(len)` returns
  every block past `len` to a free list. The tests in `test_rollback.cpp` run
  random walks of "feed 1–6 tokens" and "roll back to a random length" with
  block sizes from 1 to 64, and after every feed the logits must equal those of
  a fresh model that only saw the current sequence. Freed blocks are filled
  with NaN in these tests, so freeing a block too early fails loudly instead of
  passing because the same block came straight back. The CUDA backend keeps a
  contiguous cache, where rollback just moves the length back.
- **Tree attention.** Each tree node sits at position `base + depth` and
  attends to the cached sequence plus its own ancestors. After verification,
  `keep_tree_path` moves the accepted path's K/V rows down to consecutive
  positions and drops the rest. A node's index is never less than its depth,
  so the rows can be moved in place, in path order.
- **Why trees lose on a CPU.** The CPU matmul reads each weight row once for
  up to 4 tokens, so a chain of 4 (5 target rows) costs about 2 sweeps over
  the weights while an 8-node tree (9 rows) costs about 3. The draft model
  also runs `width` rows per level instead of 1. On a GPU a pass over 10 or
  30 rows costs about the same as one over 5.
- **float32 on the CPU.** Weights are stored as BF16 on disk and converted
  exactly to float32 at load time, which doubles memory (6 GB for the 1.5B)
  but keeps greedy output comparable token for token with transformers. In
  lower precision, a verify pass over γ+1 rows rounds differently from a
  one-token decode step and can flip near-ties.
