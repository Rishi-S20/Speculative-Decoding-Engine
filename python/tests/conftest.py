"""Shared test helpers: tiny random-weight Qwen2 models.

The tests do not download anything. They build two tiny Qwen2-architecture
models with random weights (same code path as the real Qwen2.5 models, just
far smaller) so they run in seconds on any laptop. The correctness properties
we test hold for ANY pair of models that share a vocabulary.
"""

import copy
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def tiny_qwen(seed: int, vocab_size: int = 64, layers: int = 2, hidden: int = 32,
              logit_scale: float = 1.0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab_size, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config)
    with torch.no_grad():  # sharpen the output distribution a bit
        model.lm_head.weight.mul_(logit_scale)
    # float64 so the batched verify pass and the one-token-at-a-time baseline
    # agree to many more digits than any gap between the top two logits.
    return model.double().eval()


def noisy_copy(model, noise: float, seed: int):
    """A "draft" that is the target plus random noise on every weight.

    Two unrelated random models would almost never agree, so the accept
    branch would never run. A noisy copy agrees often but not always, which
    is what a real draft model looks like.
    """
    torch.manual_seed(seed)
    draft = copy.deepcopy(model)
    with torch.no_grad():
        for param in draft.parameters():
            param.add_(torch.randn_like(param) * param.std() * noise)
    return draft


@pytest.fixture(scope="session")
def target_model():
    return tiny_qwen(seed=1, logit_scale=20.0)


@pytest.fixture(scope="session")
def draft_model(target_model):
    return noisy_copy(target_model, noise=0.5, seed=2)
