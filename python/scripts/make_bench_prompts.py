"""Build the benchmark prompt set for the C++ engine (roadmap step 5).

Writes cpp/bench/prompts.json: for each task, prompts as text and as token
ids (chat template applied), so the C++ benchmark needs no tokenizer.

Tasks (the first --per-task items of each):
  code   HumanEval (openai/openai_humaneval): complete the function
  math   GSM8K (openai/gsm8k test split): word problems, step by step
  chat   MT-Bench first turns (HuggingFaceH4/mt_bench_prompts)
  json   hand-written agent / tool-call prompts: answer with JSON that
         reuses names and values from the prompt
  edit   hand-written "rewrite this code" prompts: the answer repeats most
         of the input, the best case for n-gram lookup

    python scripts/make_bench_prompts.py --per-task 4

Needs `transformers` and `pyarrow` (no torch).
"""

import argparse
import io
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cpp" / "bench" / "prompts.json"
HF_DATASETS_URL = "https://huggingface.co/datasets/"


def fetch(path: str) -> bytes:
    with urllib.request.urlopen(HF_DATASETS_URL + path, timeout=60) as r:
        return r.read()


def humaneval(n):
    t = pq.read_table(io.BytesIO(fetch("openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet")))
    return [f"Complete this Python function. Reply with the full function only.\n\n```python\n{p}```"
            for p in t.column("prompt").to_pylist()[:n]]


def gsm8k(n):
    t = pq.read_table(io.BytesIO(fetch("openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet")))
    return [q + "\nSolve it step by step." for q in t.column("question").to_pylist()[:n]]


def mt_bench(n):
    rows = [json.loads(line) for line in fetch("HuggingFaceH4/mt_bench_prompts/resolve/main/raw/question.jsonl").decode().splitlines()]
    # Skip the math/coding/extraction categories: those are covered above.
    keep = [r["prompt"][0] for r in rows if r["category"] in ("writing", "roleplay", "humanities", "stem", "reasoning")]
    return keep[:n]


JSON_PROMPTS = [
    """You can call this tool:
{"name": "search_flights", "parameters": {"origin": "string (IATA code)", "destination": "string (IATA code)", "date": "string (YYYY-MM-DD)", "passengers": "integer", "cabin": "economy | business"}}
User: Find me two business class seats from SFO to JFK on 2026-03-14.
Reply with only the JSON tool call: {"name": ..., "arguments": {...}}.""",
    """Convert this record to JSON with the keys "id", "name", "email", "roles" (a list) and "active" (a boolean):
id: 4821; name: Priya Natarajan; email: priya.natarajan@example.com; roles: admin, editor, reviewer; active: yes
Then do the same for: id: 4822; name: Marco Bellini; email: marco.bellini@example.com; roles: editor; active: no
Reply with a JSON list of both records only.""",
    """Tool result from get_weather:
{"city": "Lisbon", "forecast": [{"day": "Mon", "high_c": 19, "low_c": 12, "rain_mm": 0}, {"day": "Tue", "high_c": 17, "low_c": 11, "rain_mm": 4}, {"day": "Wed", "high_c": 16, "low_c": 10, "rain_mm": 9}]}
Reply with JSON of the form {"city": ..., "rainy_days": [...], "warmest_day": {"day": ..., "high_c": ...}} using the tool result.""",
    """Here is an order:
{"order_id": "A-1093", "items": [{"sku": "KB-77", "name": "Mechanical keyboard", "qty": 1, "price": 89.0}, {"sku": "MS-12", "name": "Wireless mouse", "qty": 2, "price": 24.5}, {"sku": "PD-03", "name": "Desk pad", "qty": 1, "price": 15.0}]}
Return the same JSON with a "line_total" field added to every item and an "order_total" field at the top level.""",
]

EDIT_PROMPTS = [
    """Add type hints and a docstring to this function. Do not change its logic. Reply with the code only.

```python
def merge_intervals(intervals):
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```""",
    """Rename the variable `tmp` to `total` everywhere in this code and reply with the full code only.

```python
def summarize(orders):
    tmp = 0
    for order in orders:
        for item in order["items"]:
            tmp += item["qty"] * item["price"]
    if tmp > 1000:
        tmp = tmp * 0.95
    return round(tmp, 2)
```""",
    """Convert this JavaScript function to TypeScript with explicit types. Reply with the code only.

```javascript
function groupBy(items, key) {
  const groups = {};
  for (const item of items) {
    const k = item[key];
    if (!groups[k]) groups[k] = [];
    groups[k].push(item);
  }
  return groups;
}
```""",
    """Fix the off-by-one error in this C++ function and reply with the corrected function only.

```cpp
int sum_first_n(const std::vector<int>& v, int n) {
  int total = 0;
  for (int i = 0; i <= n; ++i) {
    total += v[i];
  }
  return total;
}
```""",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-task", type=int, default=4)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    n = args.per_task
    tasks = {"code": humaneval(n), "math": gsm8k(n), "chat": mt_bench(n),
             "json": JSON_PROMPTS[:n], "edit": EDIT_PROMPTS[:n]}
    out = {"tokenizer": args.tokenizer, "tasks": {}}
    for task, prompts in tasks.items():
        items = []
        for p in prompts:
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            items.append({"prompt": p, "ids": tok(text).input_ids})
        out["tasks"][task] = items
        print(f"{task}: {len(items)} prompts, {sum(len(i['ids']) for i in items) // len(items)} tokens on average")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
