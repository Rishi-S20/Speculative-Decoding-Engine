# CPU benchmark: Drafters and γ

Qwen2.5-0.5B-Instruct drafting for Qwen2.5-1.5B-Instruct on a 4-core x86 CPU (float32, OpenBLAS), greedy, 128 new tokens, 4 prompts per task from `prompts.json`. Every speculative output equals the baseline's. Raw runs: `results_cpu_step5.json`.

`specdec_bench --configs baseline,model:2,model:4,model:8,ngram:4,ngram:8,combined:4`

| Task | Config | Tokens/s | Speedup | α | Tokens per target pass |
|---|---|---|---|---|---|
| chat | baseline | 5.35 | 1.00× | – | 1.00 |
| chat | model:2 | 5.92 | 1.11× | 0.68 | 2.34 |
| chat | model:4 | 5.62 | 1.05× | 0.51 | 2.98 |
| chat | model:8 | 4.05 | 0.76× | 0.35 | 3.68 |
| chat | ngram:4 | 5.12 | 0.96× | 0.06 | 1.09 |
| chat | ngram:8 | 4.26 | 0.80× | 0.03 | 1.09 |
| chat | combined:4 | 5.58 | 1.04× | 0.39 | 2.52 |
| code | baseline | 5.56 | 1.00× | – | 1.00 |
| code | model:2 | 7.07 | 1.27× | 0.96 | 2.92 |
| code | model:4 | 8.13 | 1.46× | 0.95 | 4.73 |
| code | model:8 | 8.25 | 1.48× | 0.90 | 8.00 |
| code | ngram:4 | 10.51 | 1.89× | 0.55 | 2.77 |
| code | ngram:8 | 9.71 | 1.75× | 0.45 | 3.46 |
| code | combined:4 | 10.70 | 1.92× | 0.65 | 3.49 |
| edit | baseline | 5.37 | 1.00× | – | 1.00 |
| edit | model:2 | 7.37 | 1.37× | 0.95 | 2.89 |
| edit | model:4 | 8.26 | 1.54× | 0.92 | 4.66 |
| edit | model:8 | 8.28 | 1.54× | 0.85 | 7.70 |
| edit | ngram:4 | 9.07 | 1.69× | 0.45 | 2.17 |
| edit | ngram:8 | 7.83 | 1.46× | 0.33 | 2.50 |
| edit | combined:4 | 9.20 | 1.71× | 0.61 | 3.37 |
| json | baseline | 5.64 | 1.00× | – | 1.00 |
| json | model:2 | 6.97 | 1.24× | 0.95 | 2.89 |
| json | model:4 | 7.72 | 1.37× | 0.90 | 4.56 |
| json | model:8 | 7.49 | 1.33× | 0.83 | 7.62 |
| json | ngram:4 | 7.36 | 1.30× | 0.32 | 1.92 |
| json | ngram:8 | 6.26 | 1.11× | 0.20 | 2.05 |
| json | combined:4 | 8.03 | 1.42× | 0.50 | 2.94 |
| math | baseline | 5.85 | 1.00× | – | 1.00 |
| math | model:2 | 7.46 | 1.28× | 0.85 | 2.67 |
| math | model:4 | 8.06 | 1.38× | 0.76 | 4.00 |
| math | model:8 | 7.29 | 1.25× | 0.65 | 6.10 |
| math | ngram:4 | 6.80 | 1.16× | 0.19 | 1.41 |
| math | ngram:8 | 5.63 | 0.96× | 0.12 | 1.47 |
| math | combined:4 | 7.57 | 1.29× | 0.44 | 2.74 |
