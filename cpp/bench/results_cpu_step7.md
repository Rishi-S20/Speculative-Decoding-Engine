# CPU benchmark: chain versus tree drafting

Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct on a 4-core x86 CPU (float32, OpenBLAS), greedy, 128 new tokens, 4 prompts per task from `prompts.json`. Every speculative output equals the baseline's. Raw runs: `results_cpu_step7.json`.

`specdec_bench --configs baseline,model:4,tree:4x1x1,tree:4x2x2,tree:6x2x2,tree:4x3x3`

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ (tree: nodes) |
|---|---|---|---|---|---|---|
| chat | baseline | 5.79 | 1.00× | – | 1.00 | – |
| chat | model:4 | 6.18 | 1.07× | 0.51 | 2.98 | 3.90 |
| chat | tree:4x1x1 | 6.00 | 1.04× | 0.50 | 2.99 | 4.00 |
| chat | tree:4x2x2 | 5.58 | 0.97× | 0.33 | 3.65 | 8.00 |
| chat | tree:6x2x2 | 4.72 | 0.82× | 0.27 | 4.18 | 12.00 |
| chat | tree:4x3x3 | 5.12 | 0.89× | 0.24 | 3.92 | 12.00 |
| code | baseline | 5.67 | 1.00× | – | 1.00 | – |
| code | model:4 | 8.95 | 1.58× | 0.95 | 4.73 | 3.94 |
| code | tree:4x1x1 | 8.50 | 1.50× | 0.94 | 4.78 | 4.00 |
| code | tree:4x2x2 | 6.90 | 1.22× | 0.49 | 4.92 | 8.00 |
| code | tree:6x2x2 | 6.59 | 1.16× | 0.48 | 6.75 | 12.00 |
| code | tree:4x3x3 | 5.86 | 1.03× | 0.33 | 4.94 | 12.00 |
| edit | baseline | 5.45 | 1.00× | – | 1.00 | – |
| edit | model:4 | 8.07 | 1.48× | 0.92 | 4.66 | 4.00 |
| edit | tree:4x1x1 | 7.76 | 1.42× | 0.92 | 4.66 | 4.00 |
| edit | tree:4x2x2 | 6.55 | 1.20× | 0.47 | 4.79 | 8.00 |
| edit | tree:6x2x2 | 6.49 | 1.19× | 0.47 | 6.65 | 12.00 |
| edit | tree:4x3x3 | 5.70 | 1.05× | 0.32 | 4.88 | 12.00 |
| json | baseline | 5.48 | 1.00× | – | 1.00 | – |
| json | model:4 | 8.27 | 1.51× | 0.90 | 4.56 | 3.96 |
| json | tree:4x1x1 | 7.67 | 1.40× | 0.90 | 4.60 | 4.00 |
| json | tree:4x2x2 | 6.50 | 1.19× | 0.47 | 4.79 | 8.00 |
| json | tree:6x2x2 | 6.20 | 1.13× | 0.45 | 6.45 | 12.00 |
| json | tree:4x3x3 | 5.60 | 1.02× | 0.32 | 4.86 | 12.00 |
| math | baseline | 5.70 | 1.00× | – | 1.00 | – |
| math | model:4 | 8.05 | 1.41× | 0.76 | 4.00 | 3.95 |
| math | tree:4x1x1 | 7.67 | 1.35× | 0.76 | 4.05 | 4.00 |
| math | tree:4x2x2 | 6.99 | 1.23× | 0.46 | 4.64 | 8.00 |
| math | tree:6x2x2 | 6.19 | 1.09× | 0.40 | 5.84 | 12.00 |
| math | tree:4x3x3 | 5.91 | 1.04× | 0.31 | 4.77 | 12.00 |
