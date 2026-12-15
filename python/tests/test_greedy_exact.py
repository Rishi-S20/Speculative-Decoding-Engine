"""The main correctness test: speculative greedy == plain greedy, token for token.

Greedy speculative decoding only ever emits the target's argmax token, so if
the output differs from normal greedy decoding even once, there is a bug
(usually in cache rollback or in which logit row is compared to which draft).
"""

import pytest
import torch

from specdec.speculative import greedy_generate, speculative_generate

PROMPT_IDS = [[1, 2, 3], [5], [10, 20, 30, 40, 50, 60, 7, 8]]


@pytest.mark.parametrize("gamma", [1, 2, 4, 7])
@pytest.mark.parametrize("prompt", PROMPT_IDS)
def test_matches_own_greedy(draft_model, target_model, prompt, gamma):
    expected = greedy_generate(target_model, prompt, max_new_tokens=40)
    got, stats = speculative_generate(draft_model, target_model, prompt, 40, gamma=gamma)
    assert got == expected
    assert stats.drafted > 0


@pytest.mark.parametrize("prompt", PROMPT_IDS)
def test_matches_hf_generate(draft_model, target_model, prompt):
    """Also check against Hugging Face's own greedy `generate`."""
    ids = torch.tensor([prompt])
    hf = target_model.generate(ids, max_new_tokens=40, do_sample=False, min_new_tokens=40,
                               pad_token_id=0)[0, len(prompt):].tolist()
    got, _ = speculative_generate(draft_model, target_model, prompt, 40, gamma=4)
    assert got == hf


def test_some_drafts_accepted_and_some_rejected(draft_model, target_model):
    """Make sure the test pair exercises BOTH branches of the rule."""
    _, stats = speculative_generate(draft_model, target_model, [1, 2, 3], 60, gamma=4)
    assert 0 < stats.accepted < stats.drafted, stats


def test_identical_draft_accepts_everything(target_model):
    """If the draft IS the target, every draft is accepted and every round
    emits γ + 1 tokens (γ drafts + the bonus token)."""
    gamma = 4
    got, stats = speculative_generate(target_model, target_model, [1, 2, 3], 50, gamma=gamma)
    assert stats.accepted == stats.drafted
    assert stats.accepted_per_round == [gamma] * (50 // (gamma + 1))
    assert got == greedy_generate(target_model, [1, 2, 3], 50)


def test_eos_stops_generation(draft_model, target_model):
    full = greedy_generate(target_model, [1, 2, 3], 30)
    eos = full[12]  # pretend the 13th token is end-of-sequence
    expected = full[: full.index(eos) + 1]
    got, _ = speculative_generate(draft_model, target_model, [1, 2, 3], 30, gamma=4, eos_ids={eos})
    assert got == expected
