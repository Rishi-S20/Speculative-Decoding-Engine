"""Acceptance rates by task type (code / math / chat) and draft length γ.

For each task, prompt and γ, runs the hand-written speculative loop and
records:
  α                 = accepted drafts / proposed drafts
  tokens per pass   = tokens emitted per target forward pass
  predicted         = (1 - α^(γ+1)) / (1 - α), which assumes every draft is
                      accepted independently with probability α.

    python scripts/acceptance.py --gammas 2 4 8 --temperature 0
    python scripts/acceptance.py --temperature 1.0      # rejection sampling
"""

from collections import Counter

from common import base_parser, save_json, setup

from specdec.models import encode_prompt
from specdec.prompts import PROMPTS
from specdec.speculative import SpecStats, speculative_generate


def predicted_tokens_per_pass(alpha: float, gamma: int) -> float:
    if alpha >= 1.0:
        return gamma + 1
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--gammas", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    args = parser.parse_args()
    device, tokenizer, draft, target, eos_ids = setup(args)

    summary = []
    for gamma in args.gammas:
        for task, prompts in PROMPTS.items():
            total = SpecStats()  # summed over the task's prompts
            for i, prompt in enumerate(prompts[: args.prompts_per_task]):
                ids = encode_prompt(tokenizer, prompt, device)[0].tolist()
                _, s = speculative_generate(draft, target, ids, args.max_new_tokens, gamma=gamma,
                                            temperature=args.temperature, eos_ids=eos_ids, seed=i)
                total.rounds += s.rounds
                total.drafted += s.drafted
                total.accepted += s.accepted
                total.accepted_per_round += s.accepted_per_round
            alpha = total.acceptance_rate
            hist = Counter(total.accepted_per_round)  # how many drafts were accepted in each round
            row = {
                "gamma": gamma, "task": task, "alpha": alpha,
                "tokens_per_pass": total.tokens_per_round,
                "predicted_tokens_per_pass": predicted_tokens_per_pass(alpha, gamma),
                "accepted_per_round_histogram": dict(sorted(hist.items())),
            }
            summary.append(row)
            print(f"γ={gamma} {task:5} α={alpha:.3f}  tokens/pass={row['tokens_per_pass']:.2f}  "
                  f"(formula {row['predicted_tokens_per_pass']:.2f})  "
                  f"accepted-per-round {row['accepted_per_round_histogram']}")

    tag = "greedy" if args.temperature == 0 else f"t{args.temperature:g}"
    save_json(f"acceptance_{tag}.json", {"args": vars(args), "rows": summary})


if __name__ == "__main__":
    main()
