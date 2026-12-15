# CPU benchmark: Adaptive γ and draft early stop

Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct on a 4-core x86 CPU (float32, OpenBLAS), greedy, 128 new tokens, 4 prompts per task from `prompts.json`. Every speculative output equals the baseline's. Raw runs: `results_cpu_step6.json`.

`specdec_bench --configs baseline,model:2,model:4,model:8,adaptive,stop:8,adaptive-stop`

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ |
|---|---|---|---|---|---|---|
| chat | baseline | 5.74 | 1.00× | – | 1.00 | – |
| chat | model:2 | 6.47 | 1.13× | 0.68 | 2.34 | 1.98 |
| chat | model:4 | 6.00 | 1.05× | 0.51 | 2.98 | 3.90 |
| chat | model:8 | 4.46 | 0.78× | 0.35 | 3.68 | 7.64 |
| chat | adaptive | 6.29 | 1.10× | 0.66 | 2.11 | 1.68 |
| chat | stop:8 | 6.12 | 1.07× | 0.57 | 2.91 | 3.32 |
| chat | adaptive-stop | 6.55 | 1.14× | 0.72 | 2.02 | 1.43 |
| code | baseline | 5.29 | 1.00× | – | 1.00 | – |
| code | model:2 | 6.93 | 1.31× | 0.96 | 2.92 | 1.99 |
| code | model:4 | 8.35 | 1.58× | 0.95 | 4.73 | 3.94 |
| code | model:8 | 8.15 | 1.54× | 0.90 | 8.00 | 7.79 |
| code | adaptive | 8.13 | 1.54× | 0.96 | 5.90 | 5.11 |
| code | stop:8 | 8.12 | 1.53× | 0.92 | 7.98 | 7.58 |
| code | adaptive-stop | 8.21 | 1.55× | 0.96 | 5.51 | 4.71 |
| edit | baseline | 5.45 | 1.00× | – | 1.00 | – |
| edit | model:2 | 7.31 | 1.34× | 0.95 | 2.89 | 1.99 |
| edit | model:4 | 8.29 | 1.52× | 0.92 | 4.66 | 4.00 |
| edit | model:8 | 8.16 | 1.50× | 0.85 | 7.70 | 7.86 |
| edit | adaptive | 8.31 | 1.52× | 0.95 | 5.20 | 4.45 |
| edit | stop:8 | 8.29 | 1.52× | 0.89 | 7.38 | 7.15 |
| edit | adaptive-stop | 8.62 | 1.58× | 0.94 | 5.22 | 4.48 |
| json | baseline | 5.44 | 1.00× | – | 1.00 | – |
| json | model:2 | 6.70 | 1.23× | 0.95 | 2.89 | 2.00 |
| json | model:4 | 7.58 | 1.39× | 0.90 | 4.56 | 3.96 |
| json | model:8 | 7.44 | 1.37× | 0.83 | 7.62 | 7.94 |
| json | adaptive | 7.48 | 1.38× | 0.90 | 4.84 | 4.24 |
| json | stop:8 | 8.21 | 1.51× | 0.89 | 7.57 | 7.43 |
| json | adaptive-stop | 7.51 | 1.38× | 0.91 | 4.55 | 3.88 |
| math | baseline | 5.83 | 1.00× | – | 1.00 | – |
| math | model:2 | 7.28 | 1.25× | 0.85 | 2.67 | 1.97 |
| math | model:4 | 7.82 | 1.34× | 0.76 | 4.00 | 3.95 |
| math | model:8 | 7.24 | 1.24× | 0.65 | 6.10 | 7.82 |
| math | adaptive | 7.48 | 1.28× | 0.77 | 3.20 | 2.87 |
| math | stop:8 | 7.35 | 1.26× | 0.69 | 5.95 | 7.21 |
| math | adaptive-stop | 7.54 | 1.29× | 0.77 | 3.14 | 2.79 |
