"""Save reference outputs that the C++/CUDA engine is checked against.

Writes to python/reference_data/:

  reference.json          small, committed to git:
                          for each prompt, the prompt token ids, the greedy
                          continuation from the target and from the draft,
                          the target's top-5 logits at each of the first
                          TOP5_STEPS generated steps, and what the speculative
                          loop accepted each round.

  logits_<model>.safetensors   ~6 MB each, committed so the C++ side has a fixed reference:
                          for the short raw prompt "The capital of France is":
                            input_ids              [seq]
                            logits                 [seq, vocab]   final output
                            hidden_state_<i>       [seq, hidden]  after layer i
                                                   (i = 0 is the embeddings; the
                                                   last one is after the final
                                                   RMSNorm, as in transformers)
                          plus `last_logits_<k>`   [vocab]  for each prompt k.

cpp/tests/test_reference.cpp compares against these; the per-layer hidden
states say WHICH layer first goes wrong.

Use float32 on CPU for the file you check against, so numbers are reproducible:
    python scripts/save_reference.py --device cpu
"""

import json

import torch
from safetensors.torch import save_file

from common import PYTHON_DIR, base_parser, setup

from specdec.models import encode_prompt
from specdec.prompts import PROMPTS
from specdec.speculative import greedy_generate, speculative_generate

OUT_DIR = PYTHON_DIR / "reference_data"
RAW_PROMPT = "The capital of France is"
TOP5_STEPS = 16  # generated steps with top-5 logits saved


def top_logits_per_step(model, prompt_ids, generated, k=5):
    """Run the model once over prompt+generated and return, for each generated
    position, the top-k (token, logit) pairs the model produced there."""
    seq = torch.tensor([prompt_ids + generated], device=model.device)
    logits = model(input_ids=seq).logits[0].float().cpu()
    steps = []
    for j in range(len(generated)):
        row = logits[len(prompt_ids) - 1 + j]
        vals, idx = row.topk(k)
        steps.append({"tokens": idx.tolist(), "logits": [round(v, 5) for v in vals.tolist()]})
    return steps


@torch.no_grad()
def main():
    parser = base_parser(__doc__)
    parser.set_defaults(max_new_tokens=64, prompts_per_task=1)
    parser.add_argument("--gamma", type=int, default=4)
    args = parser.parse_args()
    device, tokenizer, draft, target, eos_ids = setup(args)
    OUT_DIR.mkdir(exist_ok=True)

    prompts = [("raw", RAW_PROMPT, False)] + [
        (task, p, True) for task, ps in PROMPTS.items() for p in ps[: args.prompts_per_task]
    ]
    records = []
    tensors = {"draft": {}, "target": {}}
    n = args.max_new_tokens
    for idx, (task, prompt, chat) in enumerate(prompts):
        ids = encode_prompt(tokenizer, prompt, device, chat=chat)[0].tolist()
        target_out = greedy_generate(target, ids, n, eos_ids)
        draft_out = greedy_generate(draft, ids, n, eos_ids)
        spec, stats = speculative_generate(draft, target, ids, n, gamma=args.gamma, eos_ids=eos_ids)
        if spec != target_out:
            raise RuntimeError(f"speculative greedy differs from greedy on prompt {idx}")
        records.append({
            "task": task, "prompt": prompt, "chat_template": chat, "prompt_ids": ids,
            "target_greedy": target_out, "target_greedy_text": tokenizer.decode(target_out),
            "draft_greedy": draft_out,
            "target_top5_per_step": top_logits_per_step(target, ids, target_out[:TOP5_STEPS]),
            "speculative": {"gamma": args.gamma, "accepted_per_round": stats.accepted_per_round,
                            "acceptance_rate": stats.acceptance_rate},
        })
        for name, model in (("draft", draft), ("target", target)):
            out = model(input_ids=torch.tensor([ids], device=device), output_hidden_states=idx == 0)
            tensors[name][f"last_logits_{idx}"] = out.logits[0, -1].float().cpu()
            if idx == 0:
                tensors[name]["input_ids"] = torch.tensor(ids, dtype=torch.int64)
                tensors[name]["logits"] = out.logits[0].float().cpu()
                for i, h in enumerate(out.hidden_states):
                    tensors[name][f"hidden_state_{i}"] = h[0].float().cpu()
        print(f"[{task}] {len(ids)} prompt tokens -> {tokenizer.decode(target_out[:20])!r}...")

    meta = {"draft_model": args.draft, "target_model": args.target, "dtype": args.dtype,
            "device": device.type, "torch": torch.__version__,
            "note": "Greedy outputs; speculative output was checked equal to target_greedy."}
    (OUT_DIR / "reference.json").write_text(json.dumps({"meta": meta, "prompts": records}, indent=1))
    for name, t in tensors.items():
        # clone(): safetensors refuses tensors that share storage, and
        # `logits` and `last_logits_0` are views of one output.
        save_file({key: v.contiguous().clone() for key, v in t.items()},
                  str(OUT_DIR / f"logits_{name}.safetensors"))
    print(f"saved reference data to {OUT_DIR}")


if __name__ == "__main__":
    main()
