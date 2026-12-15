# C++ engine

A from-scratch Qwen2 inference engine in C++20, built up step by step into a
speculative decoding engine. The Python code in [`../python`](../python) is
the reference it is checked against.

| Roadmap step | Status |
|---|---|
| 2. Target model forward pass (CPU) | ✅ matches transformers to ~1e-4, greedy output identical |
| 2. CUDA backend (cuBLAS + own kernels, f32 or bf16 weights) | ✍️ written and compiles (CI checks the build), **not yet run on a GPU**; see [Running on a GPU](#running-on-a-rented-gpu) |
| 3. Speculative loop (greedy + rejection sampling) | ✅ same output and same per-round acceptance as the Python loop |
| 4. KV cache rollback | ✅ paged KV cache on CPU (blocks freed on rollback), fuzz-tested at every block boundary; CUDA keeps a contiguous cache with the same rollback |
| 5. N-gram drafter + benchmarks by task | ✅ see [Step 5 results](#step-5-results-which-drafter-wins-where) |
| 6. Adaptive γ + draft early stop | ✅ see [Step 6 results](#step-6-results-adaptive-γ) |
| 7. Advanced: tree drafting | ✅ see [Step 7 results](#step-7-results-tree-drafting) |

## Build and test (Mac or Linux)

You need CMake ≥ 3.20 and a C++20 compiler (Xcode command-line tools on a
Mac). GoogleTest is used from your system if installed
(`brew install googletest`), otherwise CMake downloads it.

```bash
cd cpp
cmake -S . -B build              # Release build by default
cmake --build build -j
ctest --test-dir build           # unit tests, ~1 s, no downloads
```

On a Mac the build links Apple's **Accelerate** framework for big matrix
multiplies; on Linux it uses OpenBLAS if installed
(`apt install libopenblas-dev`). Pass `-DSPECDEC_USE_BLAS=OFF` to use only
the hand-written kernels. `-DSPECDEC_CUDA=ON` adds the GPU backend (NVIDIA
only, needs the CUDA toolkit; see below).

### Checking against the Python reference

The reference tests load the real models and compare against
`python/reference_data/` (written by `python/scripts/save_reference.py` with
transformers in float32):

```bash
scripts/download_models.sh                 # ~4 GB into ~/models
./build/specdec_tests                      # or SPECDEC_MODELS_DIR=/path ./build/specdec_tests
```

They check, for the 0.5B draft and the 1.5B target:

- the hidden state after **every layer** for "The capital of France is"
  (so a bug points straight at the first layer that goes wrong),
- the full logits, and the last-position logits for all 4 reference prompts,
- the target's top-5 logits at each of the first 16 generated steps,
- **64 greedy tokens per prompt, generated with the KV cache, equal to
  transformers' output token for token.**

Results on a 4-core cloud x86 CPU (fp32, OpenBLAS):

| | Max \|logit diff\| | Greedy tokens matching | Decode speed |
|---|---|---|---|
| Qwen2.5-0.5B (draft) | 6e-5 | 256 / 256 | ~16 tokens/s |
| Qwen2.5-1.5B (target) | 1.8e-4 | 256 / 256 | ~5.5 tokens/s |

Decode speed is about what PyTorch got on the same machine (~6 tokens/s for
the 1.5B): one token reads all 6 GB of fp32 weights, so memory bandwidth is
the limit. Your Mac will be faster.

### Speculative decoding results (step 3)

`ReferenceSpeculative.GreedyMatchesPythonRoundByRound` runs the 0.5B → 1.5B
pair at γ = 4 on the 4 reference prompts. The output equals the target's
greedy output, and the number of drafts accepted in **every round** equals
what the Python loop recorded. The rejection-sampling rule is checked with
chi-square tests: on the rule alone (any q gives the target's p, including
the bonus token), and on the full loop with tiny models, where the joint
distribution of the first two tokens must equal the target's exactly.

Greedy, γ = 4, 128 new tokens, same 4-core x86 CPU, against plain greedy
decoding with the 1.5B target in this engine (`specdec_speculative --baseline`):

| Prompt | α | Tokens per target pass | Speedup | Python loop (step 1) |
|---|---|---|---|---|
| Code | 0.94 | 4.57 | **1.42×** | 1.27× |
| Math | 0.85 | 4.27 | **1.50×** | 1.24× |
| Raw "The capital of France is" | 0.58 | 3.28 | 1.11× | |
| Chat | 0.49 | 2.91 | 0.97× | 0.88× |

The draft takes about half the time. On a CPU the 0.5B costs about a third
of the 1.5B per token, far above the plan's 10–20% rule of thumb. A 7B
target on a GPU is where the speedup should grow.

### Step 5 results: which drafter wins where

`specdec_bench` runs greedy decoding with every drafter and γ on 4 prompts
per task: HumanEval (code), GSM8K (math), MT-Bench writing/reasoning (chat),
hand-written JSON tool-call prompts (json), and "rewrite this code" prompts
(edit). It used 128 new tokens with the 0.5B → 1.5B pair on the 4-core x86
CPU. All 140 speculative runs gave output identical to plain greedy decoding.
Raw numbers are in `bench/results_cpu.json`, and the full table in
`bench/results_cpu.md`.

Speedup over plain decoding (α in brackets):

| Task | Draft model γ=2 | Draft model γ=4 | Draft model γ=8 | N-gram γ=4 | N-gram + model γ=4 |
|---|---|---|---|---|---|
| Code | 1.27× (0.96) | 1.46× (0.95) | 1.48× (0.90) | 1.89× (0.55) | **1.92×** (0.65) |
| Edit | 1.37× (0.95) | 1.54× (0.92) | 1.54× (0.85) | 1.69× (0.45) | **1.71×** (0.61) |
| JSON | 1.24× (0.95) | 1.37× (0.90) | 1.33× (0.83) | 1.30× (0.32) | **1.42×** (0.50) |
| Math | 1.28× (0.85) | **1.38×** (0.76) | 1.25× (0.65) | 1.16× (0.19) | 1.29× (0.44) |
| Chat | **1.11×** (0.68) | 1.05× (0.51) | 0.76× (0.35) | 0.96× (0.06) | 1.04× (0.39) |

What this says about the plan's questions:

- **Task type matters most.** Code, edits and JSON accept 90–95% of model
  drafts, while open chat accepts 50–68% and barely breaks even. Large γ
  only pays off when α is high (code, edit). On chat, γ = 8 is slower than
  no speculation.
- **N-gram lookup beats the draft model when the answer copies the prompt**
  (code: HumanEval answers repeat the signature and docstring; edit). It
  accepts fewer tokens, but its drafts are free, while on a CPU the 0.5B
  draft costs about a third of the target. It loses on math and chat, where
  there's little to copy, but it costs nearly nothing there (0.96×).
- **Combining helps.** Using the n-gram draft when it matches and the model
  otherwise is the best or near-best choice on 4 of 5 tasks. On a GPU, where
  the draft model is relatively cheaper, the balance should shift toward the
  model drafter, so rerun this there.
- **No fixed γ is best everywhere** (2 for chat, 4 for math, 4–8 for code).
  That's the motivation for step 6, adaptive γ.

### Step 6 results: adaptive γ

Two ways to stop guessing γ by hand:

- **`AdaptiveGamma`** (`gamma_policy.h`) keeps moving averages of α and of
  the draft and target times. Each round it picks the γ that maximises
  expected tokens per second, `E(α, γ) / (t_target·(1 + βγ) + γ·t_draft)`.
- **Draft early stop** (`ModelDrafter(model, stop_below)`): the draft model
  stops a round as soon as it gives its own token less than 40% probability,
  like Hugging Face's assisted generation.

Same benchmark as step 5 (greedy, 128 tokens, 4 prompts per task, 4-core
CPU, 0.5B → 1.5B). It's a separate run, so the fixed-γ numbers moved a few
percent from step 5 because of timing noise. All 140 outputs again equal
plain greedy. Full table: `bench/results_cpu_step6.md`.

| Task | Best fixed γ | Fixed γ=4 | Adaptive | Stop at 40%, γ≤8 | Adaptive + stop |
|---|---|---|---|---|---|
| Chat | 1.13× (γ=2) | 1.05× | 1.10× | 1.07× | **1.14×** (mean γ 1.4) |
| Code | **1.58×** (γ=4) | **1.58×** | 1.54× | 1.53× | 1.55× (mean γ 4.7) |
| Edit | 1.52× (γ=4) | 1.52× | 1.52× | 1.52× | **1.58×** (mean γ 4.5) |
| JSON | 1.39× (γ=4) | 1.39× | 1.38× | **1.51×** | 1.38× (mean γ 3.9) |
| Math | **1.34×** (γ=4) | **1.34×** | 1.28× | 1.26× | 1.29× (mean γ 2.8) |
| Mean | – | 1.38× | 1.36× | 1.38× | **1.39×** |

The answer to the plan's question "does adaptive γ beat the best fixed γ?"
is **no, it matches it, without being told the task**. Adaptive + stop lands
within about 4% of the best fixed γ on every task and beats it on chat and
edit. It also learns the right shape: it drafts about 1.4 tokens a round on
chat and about 4.7 on code. Fixed γ = 4 happens to be close to optimal for
4 of the 5 tasks here, so there was little to win on this CPU, and the gaps
are close to the run-to-run noise (about ±3%). Adaptive γ should matter more
where the best γ varies more: a GPU, where drafts are relatively cheaper and
larger γ pays off on easy text, or long answers that switch between
boilerplate and free text.

### Step 7 results: tree drafting

A chain of γ drafts is lost at its first wrong guess. A **token tree**
hedges. At each level the draft model offers its top `branch` next tokens
for every frontier node, and the `width` most likely of them (by cumulative
draft probability) join the tree. The target then scores **every node in
one forward pass**. Each node sits at position `base + depth` and attends
only to the cached sequence and its own ancestors (tree attention,
`attention_tree` in `ops_cpu.cpp`). We keep the longest root-to-leaf path
that matches the target's own greedy choices, plus the target's next token.
`keep_tree_path` then compacts that path's K/V rows in the cache and drops
the rest. This is the SpecInfer / Medusa / EAGLE idea, with the draft model
as the tree builder.

`tree:DxWxB` in `specdec_bench` means depth D, width W, branch B. So
`tree:4x1x1` is a chain of 4 that runs through the tree code path, and
`tree:4x2x2` keeps 2 nodes per level. Same benchmark as steps 5 and 6
(greedy, 128 tokens, 4 prompts per task, 4-core CPU, 0.5B → 1.5B). All 120
outputs equal plain greedy. Full table: `bench/results_cpu_step7.md`.

| Task | Chain γ=4 | tree:4x1x1 | tree:4x2x2 | tree:6x2x2 | tree:4x3x3 |
|---|---|---|---|---|---|
| Speedup on CPU |  |  |  |  |  |
| Chat | **1.07×** | 1.04× | 0.97× | 0.82× | 0.89× |
| Code | **1.58×** | 1.50× | 1.22× | 1.16× | 1.03× |
| Edit | **1.48×** | 1.42× | 1.20× | 1.19× | 1.05× |
| JSON | **1.51×** | 1.40× | 1.19× | 1.13× | 1.02× |
| Math | **1.41×** | 1.35× | 1.23× | 1.09× | 1.04× |
| Tokens per target pass |  |  |  |  |  |
| Chat | 2.98 | 2.99 | 3.65 | **4.18** | 3.92 |
| Code | 4.73 | 4.78 | 4.92 | **6.75** | 4.94 |
| Math | 4.00 | 4.05 | 4.64 | **5.84** | 4.77 |

The trees do what they should: each target pass yields more tokens. On chat,
where the draft model is often unsure, a 4-deep tree with 2 nodes per level
gets 3.65 tokens per pass against 2.98 for the chain. **On this CPU that
doesn't pay**, because the extra nodes aren't free here. The CPU matmul reads
each weight row once for up to 4 tokens. So a chain of 4 (5 target rows)
costs about 2 weight sweeps, while an 8-node tree (9 rows) costs about 3. The
draft model also runs `width` rows per level instead of 1. The tree path
itself costs little: `tree:4x1x1` is within about 5% of the plain chain, and
some of that gap is run-to-run noise.

The GPU is where trees should win. Memory bandwidth bounds a decode step on
a GPU, so a target pass over 10 or 30 rows costs about the same as over 5.
In that regime, tokens per target pass is close to the speedup, before the
draft model's cost is subtracted. This is the main thing to measure on the
GPU. The CUDA backend doesn't have tree attention yet (`supports_tree()` is
false there), so that's the next piece of GPU work.

### Generating text

There is no tokenizer in C++ yet, so ids go in and out through a small Python
helper:

```bash
ids=$(python ../python/scripts/tokenize_prompt.py "Write a haiku about caches.")
./build/specdec_generate --model ~/models/Qwen2.5-1.5B-Instruct --ids "$ids" --max-new 48 \
  | xargs python ../python/scripts/tokenize_prompt.py --decode
```

`specdec_generate` prints load time, the matmul backend, prefill time and
decode tokens/s on stderr. `SPECDEC_THREADS=N` sets the thread count.

Speculative decoding, compared against the target alone:

```bash
ids=$(python ../python/scripts/tokenize_prompt.py "Write a quicksort in C.")
./build/specdec_speculative --draft ~/models/Qwen2.5-0.5B-Instruct \
    --target ~/models/Qwen2.5-1.5B-Instruct --ids "$ids" --gamma 4 --max-new 128 --baseline
# add --temperature 0.8 --seed 1 for rejection sampling
```

## Running on a rented GPU

The CUDA backend (`src/cuda/cuda_model.cu`) has the same `Model` interface,
tree attention included, so the speculative loop and tree drafting run on it
unchanged. It has been compiled but never run, because there is no GPU where
it was written. The first run is the test.

### One-shot run on Kaggle (free)

`scripts/kaggle_gpu.sh` does the whole GPU batch in one go: it builds for the
GPU it finds, downloads the models, runs every CUDA test, then benchmarks
chain vs tree drafting in f32 and bf16. In a Kaggle notebook, under Settings
pick **Accelerator: GPU T4 x2** and turn **Internet** on, then run one cell:

```bash
!git clone --depth 1 https://github.com/Rishi-S20/Speculative-Decoding-Engine
!bash Speculative-Decoding-Engine/cpp/scripts/kaggle_gpu.sh
```

It takes roughly 30 to 45 minutes. Results go to
`/kaggle/working/gpu_results/` (also packed as `gpu_results.tar.gz`), with
`summary.md` holding everything at a glance: the test verdict and any
failures, the numbers the tests print, and one chain-vs-tree table per
dtype. The rest is the raw material: `tests_cuda.log` / `.xml`,
`bench_cuda_*.json`, build and run logs, `nvidia-smi.txt`. Avoid Kaggle's
P100 option if you can: cuBLAS has no bf16 matmul there, so bf16 tests skip
and the bf16 benchmark fails. The script also runs on any other Linux machine
with an NVIDIA GPU; see its header for the knobs (`DTYPES`, `CONFIGS`,
`MAX_NEW`, `SKIP_TESTS`, `SKIP_BENCH`).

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
works, long sequences and chunked attention, cache growth, bf16 weights are
close, the real models match transformers (f32) and generate the same 64
greedy tokens, and speculative greedy on the GPU equals the reference. Then
the tree tests: `Cuda/TreeBackend.*` runs the same tree checks as the CPU
(`test_tree_backends.cpp`: every node's logits, keeping a path, growing a
tree, a random feed/tree/rollback walk, tree speculative output equal to
greedy), each against a fresh CPU model, and `Cuda.Qwen*Tree*` /
`Cuda.TreeSpeculative*` repeat that on the real models. If something fails,
the earliest failing test points at the problem, and `TinyModel*`-style
comparisons say which layer.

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

# chain vs tree drafting over the benchmark prompts (what kaggle_gpu.sh runs):
./build/specdec_bench --device cuda --dtype f32 \
    --draft ~/models/Qwen2.5-0.5B-Instruct --target ~/models/Qwen2.5-1.5B-Instruct \
    --prompts bench/prompts.json --configs baseline,model:4,tree:4x1x1,tree:4x2x2,tree:6x4x4
```

Notes:

- `--dtype f32` keeps the exactness tests meaningful. `bf16` rounds weights
  and matmul inputs, so greedy output drifts from the f32 reference after a
  while (the plan's near-tie pitfall). Speculative greedy still equals plain
  greedy at the same dtype, apart from rare near-ties.
- Qwen2.5-7B pads its vocabulary to 152064 rows and the 0.5B to 151936. They
  share a tokenizer, and the verifier treats tokens the draft can't produce as
  q = 0.
- This first version aims to be correct, not fast. Attention is a simple
  one-block-per-(token, head) kernel, and decode launches about 10 small
  kernels per layer. Tree attention is the same kernel reading a different
  list of cache rows (the pre-tree prefix plus the node's ancestors), so a
  tree costs no more per row than a chain. Profiling with Nsight and fusing
  kernels come after the first GPU numbers.

## Code tour

Read in this order:

| File | What |
|---|---|
| `include/specdec/model.h` | The `Model` interface every backend implements: `forward(tokens, num_logits)` takes **several new tokens at once** (needed to verify γ drafts in one pass) and `truncate_cache(len)` forgets rejected drafts. |
| `src/cpu_model.cpp` | The Qwen2 forward pass: embeddings → per layer RMSNorm, fused q/k/v projection (with bias), RoPE, grouped-query causal attention over the KV cache, o_proj, residual, RMSNorm, SwiGLU MLP, residual → final norm → tied lm_head. |
| `src/ops_cpu.cpp` | The kernels: `linear` (threaded SIMD loop that reads each weight row once for up to 4 tokens, or BLAS for ≥ 16 rows), `rmsnorm`, `rope` (Hugging Face "rotate half" layout), `attention`, `silu_mul`, `softmax`, `argmax`. |
| `src/cuda/cuda_model.cu` | The same forward pass on the GPU: cuBLAS `GemmEx` for the matmuls (f32, or bf16 weights with f32 accumulation), small kernels for embedding, RMSNorm, RoPE + KV-cache write, attention, SwiGLU. |
| `src/load.cpp` | `load_model(dir, "cpu" or "cuda", "f32" or "bf16")`. |
| `src/kv_cache.cpp` | The paged KV cache: block pool, block table, free list. |
| `src/safetensors.cpp` | Memory-maps `.safetensors` files and converts BF16/F16 weights to float32. |
| `src/json.cpp` | A small JSON parser for safetensors headers, `config.json` and the reference data. |
| `src/thread_pool.cpp` | A persistent worker pool with `parallel_for`. |
| `src/generate.cpp` | Plain greedy and sampling decoding (the baselines the speculative loop must reproduce). |
| `src/speculative.cpp` | **The speculative loop**: draft → one target pass over γ+1 positions → accept/reject → (lazy) rollback. |
| `src/verify.cpp` | `verify_greedy` and `verify_sample`, ported from `python/specdec/speculative.py`. |
| `src/drafter.cpp` | The `Drafter` interface and `ModelDrafter` (a small model with its own KV cache). The n-gram drafter (step 5) will be a second implementation. |
| `src/cached_sequence.cpp` | Keeps a model's KV cache in step with the sequence: keeps the common prefix, truncates rejected drafts, feeds only new tokens. |
| `src/tree_speculative.cpp` | Step 7: `TreeDrafter` (builds a token tree with the draft model), `verify_tree_greedy`, and the tree speculative loop. The CPU model's tree support is `begin_tree` / `forward_tree` / `keep_tree_path` in `cpu_model.cpp`. |
| `src/sampling.cpp` | Softmax with temperature (in double) and a seeded RNG that gives the same numbers on Mac and Linux. |
| `tests/` | Unit tests (`test_ops`, `test_tiny_model` and `test_speculative` with random weights) and `test_reference.cpp`. |

### Things that matter for the later steps

- **Multi-token forward.** `forward()` gives token *i* position
  `cache_len() + i` and a causal mask over the cache, so feeding 5 tokens at
  once gives the same logits as feeding them one by one
  (`TinyModel.BatchedEqualsOneAtATime`). That is what lets the target check
  γ drafts in one pass.
- **Rollback (step 4).** The CPU model stores keys and values in a
  `PagedKvCache` (`kv_cache.h`): 16-token blocks from a shared pool, plus a
  block table. `truncate_cache(len)` returns every block past `len` to the
  free list, and attention reads rows through the block table. The tests in
  `test_rollback.cpp` do random walks of "feed 1–6 tokens" / "roll back to a
  random length" with block sizes 1 to 64. After every feed, the logits must
  equal a fresh model that only saw the current sequence. Freed blocks are
  filled with NaN in these tests, so freeing a block too early fails loudly
  instead of passing because the same block was handed straight back. I
  checked this by planting a floor-instead-of-ceil bug, which the tests
  caught. The CUDA backend keeps a contiguous cache, where rollback only moves
  the length back. A random-walk test checks it against the CPU model.
- **float32 everywhere** for now, so the greedy exactness test is reliable
  (the plan's fp16 near-tie pitfall). Weights are stored as BF16 on disk and
  converted exactly at load time, which doubles memory (6 GB for the 1.5B).
