# Speculative Decoding Engine

A from-scratch inference engine for Qwen2-family language models, written in
C++20 with a CPU and a CUDA backend, built around speculative decoding. A small
draft model guesses several tokens ahead, the large target model checks all of
them in one forward pass, and the output is exactly what the target would have
written on its own, just faster.

With Qwen2.5-0.5B drafting for Qwen2.5-1.5B on a free NVIDIA T4, the engine
generates code and code edits **1.8× faster** than plain decoding, JSON and math
**1.7× faster**, and open-ended chat **1.4× faster**, with output identical
token for token.

## Results

Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct, greedy decoding, 128
new tokens, 4 prompts per task: HumanEval (code), "rewrite this code" requests
(edit), hand-written JSON tool calls, GSM8K (math) and MT-Bench (chat). Every
speculative run produced exactly the same tokens as plain decoding.

### GPU: NVIDIA T4, float16 weights

| Task | Plain decoding | Speculative | Speedup | Best drafting |
|---|---|---|---|---|
| Code | 55 tokens/s | 99 tokens/s | **1.82×** | chain of 8 |
| Edit | 54 tokens/s | 99 tokens/s | **1.83×** | chain of 8 |
| JSON | 55 tokens/s | 95 tokens/s | **1.73×** | chain of 6 |
| Math | 53 tokens/s | 90 tokens/s | **1.69×** | tree (4×2×2) |
| Chat | 51 tokens/s | 72 tokens/s | **1.41×** | tree (4×2×2) |

Full tables, f32 results and a per-pass profile:
[`cpp/bench/results_cuda_t4.md`](cpp/bench/results_cuda_t4.md).

### CPU: 4 x86 cores, float32

Plain decoding of the 1.5B model runs at about 5.5 tokens/s.

| Task | Speedup | Best drafting |
|---|---|---|
| Code | **1.92×** | n-gram lookup + draft model |
| Edit | **1.71×** | n-gram lookup + draft model |
| JSON | **1.51×** | draft model with early stop |
| Math | **1.41×** | draft model, γ=4 |
| Chat | **1.14×** | adaptive γ + early stop |

Full tables: [drafters](cpp/bench/results_cpu_step5.md),
[adaptive γ](cpp/bench/results_cpu_step6.md),
[token trees](cpp/bench/results_cpu_step7.md). CPU timings vary by about ±5%
between runs.

### What we learned

- **The task matters most.** Code, edits and JSON accept 85–95% of the draft
  model's tokens; chat accepts about half, so it gains the least.
- **On a GPU, checking more drafts is nearly free.** In f16, a target pass
  over 9 tokens costs only 1.28× a single-token pass, so token trees, which
  hedge on the draft's second and third choices, beat plain chains on chat and
  math. On a CPU every extra token costs real compute, and chains always win.
- **Pick the weight type for the GPU.** In f32 the T4 runs out of compute after
  a few rows, capping speedups near 1.5× and leaving chat below 1×. bf16 is
  worse still on a T4 (no bf16 tensor cores: multi-row passes cost 5–6× a
  single-row one). Use f16 on pre-Ampere GPUs.
- **Copying beats guessing when the answer quotes the prompt.** N-gram lookup
  costs nothing and is the best CPU drafter for code and edits when combined
  with the draft model.
- **No single draft length is best everywhere.** Adaptive γ picks it per round
  and matches the best fixed setting without being told the task.

### Correctness

- The CPU forward pass matches Hugging Face transformers to within 2e-4 on
  every logit, and greedy output matches for 256 of 256 tokens on both models.
  The CUDA backend matches to 1e-4 in f32, and its f16 greedy output equals
  f32 for 256 of 256 tokens.
- The C++ speculative loop accepts exactly as many drafts per round as the
  Python reference, and chi-square tests confirm that rejection sampling
  reproduces the target's distribution.
- CI builds and tests the CPU engine on every pull request, and all 21 CUDA
  tests pass on a T4.

## How it works

Generating a token is limited by memory bandwidth: every step streams all of
the model's weights to produce one token. Scoring five tokens in one pass
costs about the same as scoring one, and speculative decoding puts that spare
compute to use.

```
Draft model guesses γ tokens:   "The cat sat" → [on] [the] [mat] [and]
Target checks all in ONE pass:  [on] ✓ [the] ✓ [mat] ✓ [and] ✗ (wanted [.])
Output: "The cat sat on the mat."  ← 4 tokens from one big-model pass
```

Each round drafts γ tokens, verifies them with one target pass, keeps the
drafts up to the first disagreement (plus one token from the target itself),
and rolls the rest back out of the KV caches. With sampling, the
accept/reject rule from Leviathan et al. keeps the output distributed exactly
as the target's. The [Python README](python/README.md#how-the-loop-works)
walks through it.

Drafting strategies:

- **Draft model:** a smaller model from the same family.
- **N-gram lookup:** copies what followed the last match of the current suffix
  earlier in the context. No model, almost free.
- **Combined:** n-gram drafts when there is a match, the draft model otherwise.
- **Adaptive γ:** sets the draft length each round from running acceptance and
  cost estimates, with an optional early stop when the draft model is unsure.
- **Token trees:** keep the draft's runner-up tokens where it is unsure and
  verify the whole tree in one pass with tree attention.

Underneath: a Qwen2 forward pass (RMSNorm, RoPE, grouped-query attention,
SwiGLU), a paged KV cache with rollback, a memory-mapped safetensors loader,
and a CUDA backend built on cuBLAS with hand-written kernels for the rest.

## Quick start

You need CMake 3.20 or newer and a C++20 compiler. On Linux, install OpenBLAS
and GoogleTest first (`apt install libopenblas-dev libgtest-dev`); on macOS the
build uses Accelerate and downloads GoogleTest itself.

```bash
cd cpp
cmake -S . -B build
cmake --build build -j
ctest --test-dir build                   # unit tests, a few seconds, no downloads

scripts/download_models.sh               # Qwen2.5 0.5B + 1.5B (~4 GB) into ~/models
./build/specdec_tests                    # adds the real-model checks against transformers
```

The engine takes token ids; a small Python helper converts text to ids and back
(`pip install transformers`):

```bash
ids=$(python ../python/scripts/tokenize_prompt.py "Write a quicksort in C.")
./build/specdec_speculative --draft ~/models/Qwen2.5-0.5B-Instruct \
    --target ~/models/Qwen2.5-1.5B-Instruct --ids "$ids" --gamma 4 --baseline
```

The tables above come from `specdec_bench`:

```bash
./build/specdec_bench --draft ~/models/Qwen2.5-0.5B-Instruct \
    --target ~/models/Qwen2.5-1.5B-Instruct --prompts bench/prompts.json \
    --configs baseline,model:2,model:4,model:8,ngram:4,combined:4,adaptive-stop,tree:4x2x2 \
    --out results.json
```

[`cpp/README.md`](cpp/README.md) covers the build options, the tools, running
on a GPU and a tour of the code.

## Repository layout

| Directory | Contents |
|---|---|
| [`cpp/`](cpp) | The engine: model backends, KV cache, drafters, speculative and tree loops, tools, benchmarks and tests. |
| [`python/`](python) | The PyTorch reference: a hand-written speculative loop, acceptance-rate experiments, and the reference logits the C++ engine is tested against. |

## Status and roadmap

| Step | Status |
|---|---|
| 1. Python reference: accept/reject rule by hand, acceptance rates by task | Done |
| 2. Qwen2 forward pass in C++ (CPU, plus a CUDA backend) | Done; CUDA verified on a T4 in f32 and f16 |
| 3. Speculative loop, greedy and rejection sampling | Done |
| 4. Paged KV cache with rollback | Done |
| 5. N-gram drafter and benchmarks by task | Done |
| 6. Adaptive γ and draft early stop | Done |
| 7. Tree drafting with tree attention | Done; exact on CPU and GPU, beats chains on chat and math on a T4 (f16) |

Next:

- A 7B target in bf16, which needs a GPU with at least 24 GB.
- Profiling with Nsight and fusing the small per-layer kernels.
- Batching several sequences over the paged KV cache.
- Constrained decoding for JSON output.

## References

- Leviathan, Kalman and Matias, 2023. *Fast Inference from Transformers via Speculative Decoding.*
- Chen et al., 2023. *Accelerating Large Language Model Decoding with Speculative Sampling.*
- Miao et al., 2024. *SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification.*
- Cai et al., 2024. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.*
- Li et al., 2024. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.*
- Saxena, 2023. *Prompt Lookup Decoding.*
- Kwon et al., 2023. *Efficient Memory Management for Large Language Model Serving with PagedAttention.*
