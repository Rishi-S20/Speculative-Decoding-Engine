# Speculative Decoding Engine

A speculative decoding engine in C++ and CUDA, built to learn C++, GPU
programming and how LLM inference really works.

A small **draft** model guesses several tokens ahead and a big **target**
model checks them all in one forward pass. Decoding is limited by memory
bandwidth, so checking γ tokens costs about the same as generating one, and
generation gets faster with **exactly the same output distribution** as the
target alone.

```
Draft model guesses γ tokens:   "The cat sat" → [on] [the] [mat] [and]
Target checks all in ONE pass:  [on] ✓ [the] ✓ [mat] ✓ [and] ✗ (wanted [.])
Output: "The cat sat on the mat."  ← 4 tokens from one big-model pass
```

## Layout

| Directory | Status | What |
|---|---|---|
| [`python/`](python) | ✅ step 1 | Reference implementation in PyTorch + 🤗 transformers: hand-written accept/reject loop, tests, benchmarks, acceptance rates, and saved reference logits for checking the C++ engine. |
| [`cpp/`](cpp) | ✅ steps 2–7 (CPU; CUDA written, untested on a GPU) | The C++20 / CUDA engine: Qwen2 forward pass (CPU done, matches transformers token for token), speculative loop (done: 1.4–1.5× on code/math on CPU), KV cache rollback, n-gram drafter, adaptive γ, tree drafting. |

Model pair for development: **Qwen2.5-0.5B-Instruct** (draft) →
**Qwen2.5-1.5B-Instruct** (target), later a 7B target on a rented GPU.

## Roadmap

1. **Python reference**: HF assisted generation, acceptance rates per task, accept/reject rule by hand.
2. **C++/CUDA target model**: Qwen forward pass (RMSNorm, RoPE, GQA, SwiGLU), cuBLAS matmuls, safetensors loading; logits checked against `python/reference_data`.
3. **Speculative loop**: draft model as a second engine instance; greedy exactness test, then full sampling rule.
4. **KV cache rollback** after rejections.
5. **N-gram drafter + experiments** on code, math, chat and agent/JSON workloads.
6. **Adaptive γ** from running acceptance estimates.
7. **Advanced**: tree drafting, batching, profiling, constrained decoding.

## Step 1 results

Measured in the cloud on a 4-core x86 CPU, float32, greedy, 128 new tokens,
5 prompts per task (`python/results/*.json`). A Mac with `mps` or a GPU will
show different speeds, so rerun there. Every speculative output matched normal
greedy decoding token for token.

**Speed (mean speedup over normal `generate`, our loop at γ = 4):**

| Task | HF assisted generation | Our loop | Our α |
|---|---|---|---|
| Code | 1.34× | 1.27× | 0.71–0.94 |
| Math | 1.17× | 1.24× | 0.63–0.94 |
| Chat | 0.95× | 0.88× | 0.37–0.61 |

Baseline is about 6 tokens/s for the 1.5B target on this CPU.

**Acceptance (greedy):**

| γ | Task | α | Tokens per target pass | Formula `(1 − α^(γ+1)) / (1 − α)` |
|---|---|---|---|---|
| 2 | code / math / chat | 0.92 / 0.88 / 0.65 | 2.81 / 2.72 / 2.30 | 2.76 / 2.65 / 2.08 |
| 4 | code / math / chat | 0.86 / 0.82 / 0.51 | 4.35 / 4.24 / 3.03 | 3.76 / 3.52 / 1.98 |
| 8 | code / math / chat | 0.78 / 0.71 / 0.33 | 7.03 / 6.53 / 3.56 | 4.04 / 3.31 / 1.48 |

With rejection sampling at temperature 1.0 and γ = 4, α is 0.88 for code, 0.71
for math and 0.45 for chat.

**What this shows so far:**

- Code and math are much easier to predict than open chat, so speculation
  pays off there and roughly breaks even or loses on chat.
- Measured tokens per pass beat the formula, and the gap widens as γ grows.
  The formula assumes each draft is accepted independently, but acceptances
  come in streaks: most rounds accept either all γ drafts or very few (see the
  `accepted_per_round_histogram` in the JSON). Easy stretches (boilerplate,
  copied numbers) are easy all the way through.
- Tokens per pass of 4 to 7 only turn into a 1.2 to 1.5× speedup, because on
  a CPU the 0.5B draft is far from free compared with the 1.5B target (the
  plan's "draft costs more than 10 to 20% of the target" pitfall). The C++
  engine with a 7B target on a GPU is where this should improve.

## Reading

- Leviathan et al. 2023, *Fast Inference from Transformers via Speculative Decoding*
- Chen et al. 2023, *Accelerating Large Language Model Decoding with Speculative Sampling*
