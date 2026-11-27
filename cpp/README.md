# C++ / CUDA engine (coming next)

Roadmap step 2 onward lives here: the Qwen2 forward pass in C++20 (CPU first,
then CUDA + cuBLAS), the speculative loop, KV cache rollback, n-gram drafting
and adaptive γ.

The Python reference in [`../python`](../python) is the source of truth while
building it:

- `python/specdec/speculative.py` has the two acceptance rules to port
  (`verify_greedy`, `verify_sample`).
- `python/reference_data/` holds the token ids, greedy outputs, logits and
  per-layer hidden states that the C++ forward pass must reproduce.
