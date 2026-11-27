"""Speed: normal generation vs speculative decoding.

Compares, on the same prompts with greedy decoding:
  1. baseline     target.generate(...)                          (HF, no speculation)
  2. hf_assisted  target.generate(..., assistant_model=draft)   (HF's speculative decoding)
  3. ours         specdec.speculative.speculative_generate      (the hand-written loop)

All three must produce the same tokens (greedy speculation is exact), so the
script also reports whether they match.

    python scripts/benchmark_hf.py --max-new-tokens 128
"""

from common import base_parser, save_json, setup, timed

from specdec.models import encode_prompt
from specdec.prompts import PROMPTS
from specdec.speculative import speculative_generate


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--gamma", type=int, default=4, help="draft tokens per round for our loop")
    args = parser.parse_args()
    device, tokenizer, draft, target, eos_ids = setup(args)
    pad = target.generation_config.pad_token_id
    n = args.max_new_tokens

    # Warm-up: the first call on a device pays one-off setup costs.
    warm = encode_prompt(tokenizer, "Hello", device)
    target.generate(warm, max_new_tokens=8, do_sample=False, pad_token_id=pad)
    target.generate(warm, max_new_tokens=8, do_sample=False, pad_token_id=pad, assistant_model=draft)

    rows = []
    for task, prompts in PROMPTS.items():
        for prompt in prompts[: args.prompts_per_task]:
            ids = encode_prompt(tokenizer, prompt, device)
            plen = ids.shape[1]
            common = dict(max_new_tokens=n, do_sample=False, pad_token_id=pad)

            base, t_base = timed(device, lambda: target.generate(ids, **common))
            hf, t_hf = timed(device, lambda: target.generate(ids, assistant_model=draft, **common))
            (ours, stats), t_ours = timed(device, lambda: speculative_generate(
                draft, target, ids[0].tolist(), n, gamma=args.gamma, eos_ids=eos_ids))

            base = base[0, plen:].tolist()
            hf = hf[0, plen:].tolist()
            row = {
                "task": task, "prompt": prompt, "new_tokens": len(base),
                "baseline_tok_s": len(base) / t_base,
                "hf_assisted_tok_s": len(hf) / t_hf,
                "ours_tok_s": len(ours) / t_ours,
                "hf_speedup": t_base / t_hf,
                "ours_speedup": t_base / t_ours,
                "ours_acceptance": stats.acceptance_rate,
                "hf_matches_baseline": hf == base,
                "ours_matches_baseline": ours == base,
            }
            rows.append(row)
            print(f"[{task:4}] {len(base):4d} tok | base {row['baseline_tok_s']:6.1f} tok/s | "
                  f"HF assisted {row['hf_assisted_tok_s']:6.1f} ({row['hf_speedup']:.2f}x) | "
                  f"ours {row['ours_tok_s']:6.1f} ({row['ours_speedup']:.2f}x, α={stats.acceptance_rate:.2f}) | "
                  f"match HF={row['hf_matches_baseline']} ours={row['ours_matches_baseline']}")

    print("\nMean speedup by task (higher is better):")
    for task in PROMPTS:
        r = [x for x in rows if x["task"] == task]
        if r:
            print(f"  {task:5} HF assisted {sum(x['hf_speedup'] for x in r) / len(r):.2f}x   "
                  f"ours {sum(x['ours_speedup'] for x in r) / len(r):.2f}x")
    save_json(f"benchmark_{device.type}.json", {"args": vars(args), "rows": rows})


if __name__ == "__main__":
    main()
