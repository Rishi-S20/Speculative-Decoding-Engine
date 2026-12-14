# C++ engine

A from-scratch Qwen2 inference engine in C++20, built up step by step into a
speculative decoding engine. The Python code in [`../python`](../python) is
the reference it is checked against.

| Roadmap step | Status |
|---|---|
| 2. Target model forward pass (CPU) | ✅ matches transformers to ~1e-4, greedy output identical |
| 2. CUDA backend | ⏳ next (needs a rented NVIDIA GPU to run) |
| 3. Speculative loop | ⏳ |
| 4. KV cache rollback | `truncate_cache()` exists and is tested; full step later |
| 5–7. N-gram drafter, adaptive γ, advanced | ⏳ |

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
the hand-written kernels.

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

## Code tour

Read in this order:

| File | What |
|---|---|
| `include/specdec/model.h` | The `Model` interface every backend implements: `forward(tokens, num_logits)` takes **several new tokens at once** (needed to verify γ drafts in one pass) and `truncate_cache(len)` forgets rejected drafts. |
| `src/cpu_model.cpp` | The Qwen2 forward pass: embeddings → per layer RMSNorm, fused q/k/v projection (with bias), RoPE, grouped-query causal attention over the KV cache, o_proj, residual, RMSNorm, SwiGLU MLP, residual → final norm → tied lm_head. |
| `src/ops_cpu.cpp` | The kernels: `linear` (threaded loop, or BLAS for ≥ 16 rows), `rmsnorm`, `rope` (Hugging Face "rotate half" layout), `attention`, `silu_mul`, `softmax`, `argmax`. |
| `src/safetensors.cpp` | Memory-maps `.safetensors` files and converts BF16/F16 weights to float32. |
| `src/json.cpp` | A small JSON parser for safetensors headers, `config.json` and the reference data. |
| `src/thread_pool.cpp` | A persistent worker pool with `parallel_for`. |
| `src/generate.cpp` | Plain greedy decoding (the baseline the speculative loop must reproduce). |
| `tests/` | Unit tests (`test_ops`, `test_tiny_model` with random weights) and `test_reference.cpp`. |

### Things that matter for the later steps

- **Multi-token forward.** `forward()` gives token *i* position
  `cache_len() + i` and a causal mask over the cache, so feeding 5 tokens at
  once gives the same logits as feeding them one by one
  (`TinyModel.BatchedEqualsOneAtATime`). That is what lets the target check
  γ drafts in one pass.
- **Rollback.** `truncate_cache(len)` just moves the length back; stale
  entries are overwritten by the next `forward()`.
  `TinyModel.TruncateForgetsDroppedTokens` checks that this equals never
  having seen the dropped tokens.
- **float32 everywhere** for now, so the greedy exactness test is reliable
  (the plan's fp16 near-tie pitfall). Weights are stored as BF16 on disk and
  converted exactly at load time, which doubles memory (6 GB for the 1.5B).
