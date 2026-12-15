"""Statistical tests for the rejection-sampling rule.

Sampling is random, so we can't compare outputs token for token. Instead we
draw many samples and check, with a chi-square test, that their histogram
matches the target distribution. The claim being tested is the key theorem
of speculative sampling: the output has EXACTLY the target's distribution,
no matter how bad the draft is.
"""

import pytest
import torch

from specdec.speculative import speculative_generate, verify_sample

# Chi-square critical values at p = 0.001, by degrees of freedom: a correct
# implementation fails for about 1 seed in 1000 (the seeds here are fixed, so
# the tests are deterministic).
CHI2_CRIT_001 = {5: 20.52, 35: 66.62}


def chi_square(counts: torch.Tensor, probs: torch.Tensor) -> float:
    expected = probs * counts.sum()
    keep = expected > 0
    assert counts[~keep].sum() == 0, "sampled a token the target gives probability 0"
    return float(((counts[keep] - expected[keep]) ** 2 / expected[keep]).sum())


def random_dist(vocab, gen):
    return torch.softmax(torch.randn(vocab, generator=gen, dtype=torch.float64) * 2, -1)


@pytest.mark.parametrize("gamma", [1, 3])
def test_first_token_follows_target(gamma):
    """First emitted token ~ p[0], whatever q is."""
    vocab, trials = 6, 20000
    gen = torch.Generator().manual_seed(0)
    p = torch.stack([random_dist(vocab, gen) for _ in range(gamma + 1)])
    q = torch.stack([random_dist(vocab, gen) for _ in range(gamma)])
    counts = torch.zeros(vocab, dtype=torch.float64)
    for _ in range(trials):
        drafts = [torch.multinomial(q[i], 1, generator=gen).item() for i in range(gamma)]
        n_acc, nxt = verify_sample(drafts, q, p, gen)
        first = drafts[0] if n_acc > 0 else nxt
        counts[first] += 1
    assert chi_square(counts, p[0]) < CHI2_CRIT_001[vocab - 1]


def test_bonus_token_follows_target():
    """With every draft accepted (q == p), the bonus token ~ p[γ]."""
    vocab, gamma, trials = 6, 2, 20000
    gen = torch.Generator().manual_seed(1)
    p = torch.stack([random_dist(vocab, gen) for _ in range(gamma + 1)])
    counts = torch.zeros(vocab, dtype=torch.float64)
    for _ in range(trials):
        drafts = [torch.multinomial(p[i], 1, generator=gen).item() for i in range(gamma)]
        n_acc, nxt = verify_sample(drafts, p[:gamma], p, gen)
        assert n_acc == gamma  # p/q == 1, so always accepted
        counts[nxt] += 1
    assert chi_square(counts, p[gamma]) < CHI2_CRIT_001[vocab - 1]


def test_full_loop_matches_target_distribution(draft_model, target_model):
    """End to end on the tiny models: the first two generated tokens, over
    many seeds, follow the target's exact joint distribution
    P(t1, t2) = p(t1 | prompt) * p(t2 | prompt, t1).

    We restrict the target to a 6-token vocabulary by masking (so the joint
    has 36 cells and a few thousand samples are enough)."""
    vocab, temperature, prompt, trials = 6, 1.0, [1, 2, 3], 3000

    def mask(_module, _inputs, logits):
        """Forward hook on lm_head: only the first `vocab` tokens can be chosen."""
        logits[..., vocab:] = float("-inf")

    # The model fixtures are shared by the whole session: remove the hooks after.
    hooks = [m.lm_head.register_forward_hook(mask) for m in (target_model, draft_model)]
    try:
        # Exact joint distribution, computed directly from the target.
        with torch.no_grad():
            first = target_model(input_ids=torch.tensor([prompt])).logits[0, -1].double()
            p1 = torch.softmax(first, -1)[:vocab]
            exact = torch.zeros(vocab, vocab, dtype=torch.float64)
            for a in range(vocab):
                logits = target_model(input_ids=torch.tensor([prompt + [a]])).logits[0, -1].double()
                exact[a] = p1[a] * torch.softmax(logits, -1)[:vocab]

        counts = torch.zeros(vocab, vocab, dtype=torch.float64)
        for seed in range(trials):
            out, _ = speculative_generate(draft_model, target_model, prompt, 2, gamma=2,
                                          temperature=temperature, seed=seed)
            counts[out[0], out[1]] += 1
    finally:
        for hook in hooks:
            hook.remove()
    assert chi_square(counts.flatten(), exact.flatten()) < CHI2_CRIT_001[35]
