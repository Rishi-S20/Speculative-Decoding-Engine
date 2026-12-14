"""Turn text into token ids for the C++ engine, and ids back into text.

The C++ engine has no tokenizer yet, so use this alongside it:

    python scripts/tokenize_prompt.py "Write a Python function that reverses a string."
    python scripts/tokenize_prompt.py --raw "The capital of France is"
    python scripts/tokenize_prompt.py --decode 12095,13,576

By default the prompt is wrapped in the Instruct chat template, exactly like
the Python scripts do. Only needs `transformers` (no torch).
"""

import argparse

from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", help="prompt text, or comma-separated ids with --decode")
    p.add_argument("--raw", action="store_true", help="don't apply the chat template")
    p.add_argument("--decode", action="store_true", help="decode comma-separated ids to text")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    if args.decode:
        print(tok.decode([int(x) for x in args.text.split(",") if x.strip()]))
        return
    text = args.text
    if not args.raw:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True)
    print(",".join(str(i) for i in tok(text).input_ids))


if __name__ == "__main__":
    main()
