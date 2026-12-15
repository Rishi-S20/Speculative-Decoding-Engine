# Speculative Decoding Engine

A from-scratch inference engine for Qwen2-family language models, written in
C++20 with a CPU and a CUDA backend, built around speculative decoding. A small
draft model proposes several tokens, the large target model checks them all in
one forward pass, and the output is exactly what the target would have produced
on its own, only faster.

On a 4-core CPU, drafting with Qwen2.5-0.5B for Qwen2.5-1.5B generates code
1.9× faster, code edits 1.7× faster and JSON tool calls 1.4–1.5× faster than
plain decoding, with greedy output identical token for token. The CPU backend
matches Hugging Face transformers to within 2e-4 on every logit. The CUDA
backend implements the same interface, tree attention included. On a free
Kaggle T4 with float16 weights, speculative decoding is 1.7–1.8× faster than
plain decoding on code, edits, JSON and math, and 1.4× on chat, where token
trees beat chains ([results](cpp/bench/results_cuda_t4.md)).

## How it works

Generating a token with a large model is limited by memory bandwidth: every
step streams all of the weights from memory to produce a single token. Scoring
five tokens in one pass costs about the same as scoring one, because the
weights are read once either way. Speculative decoding puts that spare compute
to use.

```
Draft model guesses γ tokens:   "The cat sat" → [on] [the] [mat] [and]
Target checks all in ONE pass:  [on] ✓ [the] ✓ [mat] ✓ [and] ✗ (wanted [.])
Output: "The cat sat on the mat."  ← 4 tokens from one big-model pass
```

Each round has four steps:

1. **Draft.** A cheap drafter proposes γ tokens.
2. **Verify.** The target runs once over all γ drafts and returns γ+1 rows of
   logits: its own prediction at every draft position, plus one more.
3. **Accept.** Drafts are kept while they agree with the target. Greedy
   decoding accepts a draft if it equals the target's argmax. Sampling accepts
   draft `x` with probability `min(1, p(x)/q(x))` and, on rejection, samples
   from `normalize(max(0, p − q))`, which makes every emitted token distributed
   exactly as a sample from the target. If all γ drafts survive, the extra row
   gives a free bonus token.
4. **Roll back.** The rejected drafts are dropped from the KV caches.

A round therefore emits between 1 and γ+1 tokens for one target pass. The
[Python README](python/README.md#how-the-loop-works) walks through the rule in
more detail.

The engine includes several drafters and verification schemes:

- **Draft model:** a small model from the same family with its own KV cache.
- **N-gram lookup** (prompt lookup decoding): copies the tokens that followed
  the last match of the current suffix earlier in the context. No model and
  almost free, and very effective when the output quotes the input.
- **Combined:** n-gram drafts when there is a match, the draft model otherwise.
- **Adaptive γ:** chooses the draft length each round from running estimates
  of the acceptance rate and of the draft and target costs. An optional early
  stop ends a round when the draft model is unsure of its own token.
- **Token trees** (in the style of SpecInfer, Medusa and EAGLE): the draft
  model keeps its second and third choices where it is unsure, and the target
  scores the whole tree in one pass with tree attention.

Underneath sit a Qwen2 forward pass (RMSNorm, RoPE, grouped-query attention,
SwiGLU), a paged KV cache with block-level rollback, a memory-mapped
safetensors loader, and a CUDA backend built on cuBLAS with hand-written
kernels for everything else.

## Results

All CPU numbers come from a 4-core x86 cloud machine in float32 with OpenBLAS:
Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct, greedy decoding, 128
new tokens, 4 prompts per task. The tasks are HumanEval (code), GSM8K (math),
MT-Bench writing and reasoning (chat), hand-written JSON tool calls (json) and
"rewrite this code" requests (edit); the prompts are in
[`cpp/bench/prompts.json`](cpp/bench/prompts.json). Every speculative run
produced exactly the same tokens as plain greedy decoding. Timings vary by up to
about ±5% between runs; tokens per pass are deterministic.

### Correctness

The CPU forward pass is checked against transformers (float32) layer by layer:

| Model | Max \|logit diff\| | Greedy tokens matching transformers | Decode speed |
|---|---|---|---|
| Qwen2.5-0.5B (draft) | 6e-5 | 256 / 256 | ~16 tokens/s |
| Qwen2.5-1.5B (target) | 1.8e-4 | 256 / 256 | ~5.5 tokens/s |

The C++ speculative loop also accepts exactly as many drafts in every round as
the Python reference loop. Chi-square tests confirm that rejection sampling
reproduces the target's distribution.

### Which drafter wins where

Speedup over plain decoding, with the acceptance rate α in brackets
([full table](cpp/bench/results_cpu_step5.md)):

| Task | Draft model γ=2 | Draft model γ=4 | Draft model γ=8 | N-gram γ=4 | N-gram + model γ=4 |
|---|---|---|---|---|---|
| Code | 1.27× (0.96) | 1.46× (0.95) | 1.48× (0.90) | 1.89× (0.55) | **1.92×** (0.65) |
| Edit | 1.37× (0.95) | 1.54× (0.92) | 1.54× (0.85) | 1.69× (0.45) | **1.71×** (0.61) |
| JSON | 1.24× (0.95) | 1.37× (0.90) | 1.33× (0.83) | 1.30× (0.32) | **1.42×** (0.50) |
| Math | 1.28× (0.85) | **1.38×** (0.76) | 1.25× (0.65) | 1.16× (0.19) | 1.29× (0.44) |
| Chat | **1.11×** (0.68) | 1.05× (0.51) | 0.76× (0.35) | 0.96× (0.06) | 1.04× (0.39) |

### Adaptive γ

The adaptive policy combined with the draft early stop matches the best fixed γ
without being told the task, drafting about 1.4 tokens per round on chat and
4.7 on code ([full table](cpp/bench/results_cpu_step6.md)):

| Task | Best fixed γ | Fixed γ=4 | Adaptive | Early stop, γ ≤ 8 | Adaptive + early stop |
|---|---|---|---|---|---|
| Chat | 1.13× (γ=2) | 1.05× | 1.10× | 1.07× | **1.14×** |
| Code | **1.58×** (γ=4) | **1.58×** | 1.54× | 1.53× | 1.55× |
| Edit | 1.52× (γ=4) | 1.52× | 1.52× | 1.52× | **1.58×** |
| JSON | 1.39× (γ=4) | 1.39× | 1.38× | **1.51×** | 1.38× |
| Math | **1.34×** (γ=4) | **1.34×** | 1.28× | 1.26× | 1.29× |
| Mean | | 1.38× | 1.36× | 1.38× | **1.39×** |

### Token trees

`tree:DxWxB` is a tree of depth D that keeps W nodes per level, each frontier
node offering its top B tokens; `tree:4x1x1` is a plain chain of 4 run through
the tree code ([full table](cpp/bench/results_cpu_step7.md)).

| Task | Chain γ=4 | tree:4x1x1 | tree:4x2x2 | tree:6x2x2 | tree:4x3x3 |
|---|---|---|---|---|---|
| Chat | **1.07×** | 1.04× | 0.97× | 0.82× | 0.89× |
| Code | **1.58×** | 1.50× | 1.22× | 1.16× | 1.03× |
| Edit | **1.48×** | 1.42× | 1.20× | 1.19× | 1.05× |
| JSON | **1.51×** | 1.40× | 1.19× | 1.13× | 1.02× |
| Math | **1.41×** | 1.35× | 1.23× | 1.09× | 1.04× |

Tokens per target pass for the same runs:

| Task | Chain γ=4 | tree:4x1x1 | tree:4x2x2 | tree:6x2x2 | tree:4x3x3 |
|---|---|---|---|---|---|
| Chat | 2.98 | 2.99 | 3.65 | **4.18** | 3.92 |
| Code | 4.73 | 4.78 | 4.92 | **6.75** | 4.94 |
| Edit | 4.66 | 4.66 | 4.79 | **6.65** | 4.88 |
| JSON | 4.56 | 4.60 | 4.79 | **6.45** | 4.86 |
| Math | 4.00 | 4.05 | 4.64 | **5.84** | 4.77 |

Trees do raise the number of tokens per target pass, by as much as 40% on
chat. On a CPU that doesn't pay off, because each extra row the target verifies
costs real compute, and so does each extra draft-model row per level.

### On a GPU

On a T4 with float16 weights, a pass of the 1.5B target over 9 rows costs only
1.28× a 1-row pass, so verifying more candidates is nearly free. Speedup over
plain f16 decoding, same models and prompts
([full results](cpp/bench/results_cuda_t4.md)):

| Task | Plain decoding | Chain γ=4 | Chain γ=6 | Chain γ=8 | tree:4x2x2 | tree:4x3x3 |
|---|---|---|---|---|---|---|
| Chat | 51 tokens/s | 1.29× | 1.15× | 1.00× | **1.41×** | 1.40× |
| Code | 55 tokens/s | 1.75× | 1.76× | **1.82×** | 1.61× | 1.51× |
| Edit | 54 tokens/s | 1.78× | 1.80× | **1.83×** | 1.64× | 1.55× |
| JSON | 55 tokens/s | 1.65× | **1.73×** | 1.65× | 1.54× | 1.44× |
| Math | 53 tokens/s | 1.64× | 1.55× | 1.55× | **1.69×** | 1.62× |

Trees win where the draft is wrong more often (chat, math): covering the draft's
second choice is worth more than a longer chain. Where ~90% of drafts are
accepted, a long chain is already close to ideal. In float32 the T4 runs out
of compute after a few rows (9 rows cost 1.8× one row, 33 rows 3.4×), and
chains win on every task. bfloat16 is no option on a T4: it has no bfloat16
tensor cores, and any pass over more than one row costs 5–6× a 1-row pass.

### What the numbers say

- **The task matters most.** Code, edits and JSON accept 90–95% of model
  drafts; open-ended chat accepts about half and barely breaks even.
- **N-gram lookup wins when the answer copies the prompt.** Its drafts are
  accepted less often but cost nothing, while on a CPU the 0.5B draft costs
  about a third of the 1.5B target per token.
- **Combining the two is the best or near-best choice on four of five tasks.**
- **No fixed γ is best everywhere** (2 for chat, 4 for math and JSON, 4–8 for
  code), which is what adaptive γ addresses.
- **Acceptances come in streaks.** Measured tokens per pass beat the
  independent-acceptance formula `(1 − α^(γ+1)) / (1 − α)`, increasingly so
  as γ grows, because most rounds accept either all of the drafts or very few.
  The Python results ([`python/results`](python/results)) show this
  directly.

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
