"""Loading the draft and target models.

Speculative decoding needs two models that share the SAME tokenizer:
  * a small, fast "draft" model that guesses tokens ahead, and
  * a big, accurate "target" model whose output we actually want.

Qwen2.5-0.5B and Qwen2.5-1.5B share one tokenizer and vocabulary, so a
token id means the same thing to both of them.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def pick_device(requested: str | None = None) -> torch.device:
    """Use the requested device, else Apple GPU (MPS), else CUDA, else CPU."""
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def load_model(name: str, device: torch.device, dtype: torch.dtype = torch.float32):
    """Load a causal LM onto `device`, in eval mode (from_pretrained sets it)."""
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)


def load_pair(device: torch.device, dtype: torch.dtype = torch.float32,
              draft_name: str = DRAFT_MODEL, target_name: str = TARGET_MODEL):
    """Return (tokenizer, draft_model, target_model)."""
    tokenizer = AutoTokenizer.from_pretrained(target_name)
    draft_tok = AutoTokenizer.from_pretrained(draft_name)
    # The two tokenizers must be identical, otherwise comparing draft and
    # target token ids is meaningless.
    if tokenizer.get_vocab() != draft_tok.get_vocab():
        raise ValueError(f"{draft_name} and {target_name} have different tokenizers")
    draft = load_model(draft_name, device, dtype)
    target = load_model(target_name, device, dtype)
    return tokenizer, draft, target


def encode_prompt(tokenizer, prompt: str, device: torch.device, chat: bool = True) -> torch.Tensor:
    """Turn a prompt string into a [1, seq_len] tensor of token ids.

    The Instruct models expect the chat template (system/user/assistant
    markers), so by default we wrap the prompt in it.
    """
    if chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    else:
        text = prompt
    return tokenizer(text, return_tensors="pt").input_ids.to(device)
