# Python reference implementation

Speculative decoding in plain PyTorch and Hugging Face `transformers`. It
measures how well a small draft model predicts a bigger target, and it
produces the reference data the C++ engine is tested against.

- **Draft:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Target:** `Qwen/Qwen2.5-1.5B-Instruct`

Both share one tokenizer, so token ids mean the same thing to both models.

## Setup (Mac or Linux)

```bash
cd python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                      # ~1 min, no downloads (uses tiny random models)
```

The first script run downloads the two models (~4 GB) into
`~/.cache/huggingface`. Scripts pick Apple's GPU (`mps`) automatically on a
Mac, then CUDA, then CPU; force one with `--device cpu`.

## What's here

| File | What it does |
|---|---|
| `specdec/speculative.py` | **The hand-written loop.** `verify_greedy` and `verify_sample` (the acceptance rules), `CachedModel` (a model + its KV cache with rollback) and `speculative_generate`. Start reading here. |
| `specdec/models.py` | Loads the model pair, picks the device, applies the chat template. |
| `specdec/prompts.py` | 5 code, 5 math and 5 chat prompts for the scripts below. |
| `scripts/benchmark_hf.py` | Speed: normal `generate` vs HF's built-in `assistant_model=draft` vs our loop. Also checks all three produce identical tokens. |
| `scripts/acceptance.py` | Acceptance rate α and tokens per target pass for each task and γ, next to the formula `(1 − α^(γ+1)) / (1 − α)`. |
| `scripts/save_reference.py` | Writes `reference_data/`: prompt ids, greedy outputs, top-5 logits per step, full logits and per-layer hidden states for checking the C++ engine. |
| `scripts/tokenize_prompt.py` | Text to token ids (with the chat template) and back, for the C++ tools. |
| `scripts/make_bench_prompts.py` | Builds `cpp/bench/prompts.json` from HumanEval, GSM8K, MT-Bench and hand-written JSON and edit prompts. |
| `scripts/common.py` | Shared flags, model setup, timing and result saving. |
| `tests/test_greedy_exact.py` | Speculative greedy == plain greedy, token for token (and == HF `generate`), across several γ. |
| `tests/test_sampling_rule.py` | Chi-square tests that rejection sampling reproduces the target distribution exactly, including the bonus token and the full loop. |

```bash
python scripts/benchmark_hf.py --max-new-tokens 128
python scripts/acceptance.py --gammas 2 4 8                 # greedy
python scripts/acceptance.py --gammas 4 --temperature 1.0   # rejection sampling
python scripts/save_reference.py --device cpu
```

Results go to `results/*.json`.

## How the loop works

Each round:

1. **Draft.** The 0.5B model proposes γ tokens one by one (cheap).
2. **Verify.** The 1.5B model reads `[last token, d1 … dγ]` in **one** forward
   pass. A transformer scores every position in parallel, so this one pass
   gives the target's prediction at every draft position, plus one more.
3. **Accept/reject.**
   - Greedy: accept while the draft equals the target's argmax. At the first
     mismatch, emit the target's own token instead.
   - Sampling: accept draft `x` with probability `min(1, p(x)/q(x))`. On
     rejection, sample from `normalize(max(0, p − q))` and stop. This
     makes the output distribution **exactly** the target's.
   - If all γ drafts are accepted, take a free **bonus token** from the extra
     position.
4. **Roll back** both KV caches to the accepted length, so the rejected
   drafts are forgotten.

A round therefore emits 1 to γ+1 tokens per target pass, instead of exactly 1.

## Results

Measured on a 4-core x86 cloud CPU in float32, greedy, 128 new tokens, 5
prompts per task (`results/*.json`). Every speculative output matched normal
greedy decoding token for token.

Mean speedup over normal `generate`, our loop at γ = 4:

| Task | HF assisted generation | Our loop | Our α |
|---|---|---|---|
| Code | 1.34× | 1.27× | 0.71–0.94 |
| Math | 1.17× | 1.24× | 0.63–0.94 |
| Chat | 0.95× | 0.88× | 0.37–0.61 |

The baseline is about 6 tokens/s for the 1.5B target on this CPU. The C++
engine runs the same loop faster; see the [top-level README](../README.md#results).

Acceptance with greedy decoding:

| γ | Task | α | Tokens per target pass | Formula `(1 − α^(γ+1)) / (1 − α)` |
|---|---|---|---|---|
| 2 | code / math / chat | 0.92 / 0.88 / 0.65 | 2.81 / 2.72 / 2.30 | 2.76 / 2.65 / 2.08 |
| 4 | code / math / chat | 0.86 / 0.82 / 0.51 | 4.35 / 4.24 / 3.03 | 3.76 / 3.52 / 1.98 |
| 8 | code / math / chat | 0.78 / 0.71 / 0.32 | 7.03 / 6.53 / 3.56 | 4.04 / 3.31 / 1.48 |

With rejection sampling at temperature 1.0 and γ = 4, α is 0.87 for code,
0.71 for math and 0.45 for chat.

Measured tokens per pass beat the formula, and the gap widens as γ grows. The
formula assumes each draft is accepted independently, but acceptances come in
streaks: most rounds accept either all γ drafts or very few (see
`accepted_per_round_histogram` in the JSON).

## Notes and gotchas

- **Exactness test in float32/float64.** The verify pass processes γ+1
  tokens at once, so its matmuls are shaped differently from one-token
  decoding and round slightly differently. In float16 that can flip the
  argmax at near-ties and break the "token for token" test even when the
  code is correct. The tests use float64 tiny models for this reason.
- **The draft is not free.** On a CPU the 0.5B draft costs a sizeable
  fraction of the 1.5B target, so real speedup is well below the "tokens per
  pass" number. The gap shrinks on a GPU and with a 7B target.
- **HF's assisted generation** is not a fixed-γ loop. By default it drafts up
  to 20 tokens but stops drafting early whenever the draft's confidence in
  its next token falls below a threshold (0.4, auto-tuned as it runs), so its
  draft length adapts to the text. This loop uses a fixed γ; the C++ engine's
  `AdaptiveGamma` and draft early stop are its answer to that.
