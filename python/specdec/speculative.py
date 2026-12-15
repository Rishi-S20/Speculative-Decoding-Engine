"""Speculative decoding, written by hand.

The idea in one picture:

    Draft model guesses γ tokens:   "The cat sat" -> [on] [the] [mat] [and]
    Target checks all in ONE pass:  [on] ✓ [the] ✓ [mat] ✓ [and] ✗ (wanted [.])
    Output: "The cat sat on the mat."  <- 4 tokens from one big-model pass

One "round" of the loop:
  1. DRAFT:  run the small model γ times, one token at a time, to propose
             d_1 .. d_γ. Remember the draft's probabilities q_i for each.
  2. VERIFY: run the big model ONCE on [last token, d_1, .., d_γ]. Because a
             transformer scores every position in parallel, that one pass
             gives the target's distribution p_i at every draft position,
             plus one extra position p_{γ+1} after the last draft.
  3. ACCEPT: walk through the drafts left to right and accept or reject each
             (see `verify_greedy` / `verify_sample`). At the first rejection
             we emit a replacement token and throw the remaining drafts away.
             If all γ are accepted we get a free "bonus" token from p_{γ+1}.
  4. ROLLBACK: both models' KV caches now hold entries for tokens that were
             rejected; cut them back to the accepted length.

So every round emits between 1 and γ+1 tokens for one target pass. Normal
decoding emits exactly 1.

The two `verify_*` functions are pure (no models involved) so they can be
unit-tested on tiny made-up distributions. cpp/src/verify.cpp ports them to
C++.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache


# --------------------------------------------------------------------------
# The acceptance rules (pure functions)
# --------------------------------------------------------------------------

def verify_greedy(draft_tokens: list[int], target_logits: torch.Tensor) -> tuple[int, int]:
    """Greedy acceptance rule.

    draft_tokens:  [γ] tokens the draft proposed.
    target_logits: [γ+1, vocab] target scores; row i is the target's view of
                   what should come at draft position i (row γ = bonus slot).

    Accept draft i if it equals the target's top token at that position.
    Returns (number_accepted, next_token), where next_token is the target's
    own choice at the first mismatch, or the bonus token if all matched.

    Because every emitted token is the target's argmax, the output is
    identical to plain greedy decoding with the target alone.
    """
    target_choice = target_logits.argmax(dim=-1).tolist()  # [γ+1]
    n = 0
    while n < len(draft_tokens) and draft_tokens[n] == target_choice[n]:
        n += 1
    return n, target_choice[n]


def verify_sample(draft_tokens: list[int], q: torch.Tensor | None, p: torch.Tensor,
                  generator: torch.Generator) -> tuple[int, int]:
    """Rejection-sampling acceptance rule (Leviathan et al. 2023, Chen et al. 2023).

    draft_tokens: [γ] tokens, where draft_tokens[i] was sampled from q[i].
    q:            [γ, vocab]   draft probabilities (unused, may be None, when γ = 0).
    p:            [γ+1, vocab] target probabilities (row γ = bonus slot).

    For each draft token x (left to right):
      * accept it with probability min(1, p(x) / q(x));
      * on rejection, sample a replacement from normalize(max(0, p - q))
        (the "residual": the probability mass the draft under-weighted)
        and stop.
    If every draft is accepted, sample a bonus token from p[γ].

    This guarantees each emitted token is distributed EXACTLY like a sample
    from the target. Returns (number_accepted, next_token).
    """
    for i, x in enumerate(draft_tokens):
        r = torch.rand((), generator=generator, dtype=p.dtype)
        # "r < p/q" written as "r * q < p" so we never divide.
        if r * q[i, x] < p[i, x]:
            continue  # accepted, look at the next draft
        residual = torch.clamp(p[i] - q[i], min=0)
        total = residual.sum()
        if total <= 0:  # only possible through rounding when p == q
            residual, total = p[i], p[i].sum()
        next_token = torch.multinomial(residual / total, 1, generator=generator).item()
        return i, next_token
    bonus = torch.multinomial(p[len(draft_tokens)], 1, generator=generator).item()
    return len(draft_tokens), bonus


# --------------------------------------------------------------------------
# A model plus its KV cache
# --------------------------------------------------------------------------

class CachedModel:
    """A causal LM together with its KV cache.

    The KV cache stores the attention keys/values of every token the model has
    already read, so each new call only needs to process the NEW tokens.

    Invariant used by the loop: the cache covers a prefix of the current
    sequence and never the whole thing; `feed(seq)` processes whatever part
    of `seq` is not cached yet and returns the logits for those positions.
    """

    def __init__(self, model):
        self.model = model
        self.cache = DynamicCache()
        # transformers renamed the argument `past_key_values` -> `cache` in
        # v5.x; support both so this runs on whatever version you have.
        params = inspect.signature(model.forward).parameters
        self.cache_arg = "cache" if "cache" in params else "past_key_values"

    @property
    def cached_len(self) -> int:
        return self.cache.get_seq_length()

    @torch.no_grad()
    def feed(self, seq: list[int]) -> torch.Tensor:
        """Run the model on seq[cached_len:]; returns logits [new_tokens, vocab]."""
        new = seq[self.cached_len:]
        assert new, "nothing new to feed"
        ids = torch.tensor([new], device=self.model.device)
        out = self.model(input_ids=ids, use_cache=True, **{self.cache_arg: self.cache})
        return out.logits[0].float()

    def rollback(self, length: int) -> None:
        """Forget cached tokens past `length` (C++: CachedSequence::rollback)."""
        extra = self.cached_len - length
        if extra > 0:
            # A negative argument means "remove this many tokens from the end"
            # (works on both old and new transformers versions).
            self.cache.crop(-extra)


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------

@dataclass
class SpecStats:
    """Counters for one generation. Drafts accepted in the round that hits
    end-of-sequence are counted even if they fall after the EOS token."""

    rounds: int = 0          # target forward passes (the first also prefills the prompt)
    drafted: int = 0         # draft tokens proposed
    accepted: int = 0        # draft tokens accepted
    accepted_per_round: list[int] = field(default_factory=list)  # accepted drafts each round

    @property
    def acceptance_rate(self) -> float:
        """α: fraction of draft tokens the target accepted."""
        return self.accepted / max(self.drafted, 1)

    @property
    def tokens_per_round(self) -> float:
        """Mean tokens emitted per target pass (accepted drafts + 1)."""
        return (self.accepted + self.rounds) / max(self.rounds, 1)


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """softmax(logits / T) on the CPU in float64, so the sampling maths is the
    same on every device (the rows are small: [γ+1, vocab])."""
    return torch.softmax(logits.double().cpu() / temperature, dim=-1)


@torch.no_grad()
def speculative_generate(draft_model, target_model, prompt_ids: list[int], max_new_tokens: int,
                         gamma: int = 4, temperature: float = 0.0, eos_ids: set[int] | None = None,
                         seed: int = 0) -> tuple[list[int], SpecStats]:
    """Generate up to `max_new_tokens` tokens after `prompt_ids`.

    temperature == 0 -> greedy (output equals plain greedy with the target).
    temperature  > 0 -> rejection sampling (output distributed like sampling
                        from the target at that temperature).
    Returns (new_tokens, stats).
    """
    eos_ids = eos_ids or set()
    greedy = temperature == 0
    gen = torch.Generator().manual_seed(seed)
    draft, target = CachedModel(draft_model), CachedModel(target_model)
    seq = list(prompt_ids)
    prompt_len = len(seq)
    stats = SpecStats()

    while (remaining := max_new_tokens - (len(seq) - prompt_len)) > 0:
        # Never draft past the token budget: the round also emits one extra token.
        g = min(gamma, remaining - 1)

        # 1. DRAFT: propose g tokens one at a time with the small model.
        drafts: list[int] = []
        q_rows: list[torch.Tensor] = []
        for _ in range(g):
            logits = draft.feed(seq + drafts)[-1]
            if greedy:
                tok = int(logits.argmax())
            else:
                q_i = _probs(logits, temperature)
                tok = torch.multinomial(q_i, 1, generator=gen).item()
                q_rows.append(q_i)
            drafts.append(tok)

        # 2. VERIFY: one target pass over [uncached tokens..., d_1..d_g].
        # The last g+1 rows are the target's predictions at each draft
        # position plus the bonus position.
        target_logits = target.feed(seq + drafts)[-(g + 1):]

        # 3. ACCEPT / REJECT.
        if greedy:
            n_acc, next_tok = verify_greedy(drafts, target_logits)
        else:
            n_acc, next_tok = verify_sample(drafts, torch.stack(q_rows) if g else None,
                                            _probs(target_logits, temperature), gen)
        new_tokens = drafts[:n_acc] + [next_tok]

        stats.rounds += 1
        stats.drafted += g
        stats.accepted += n_acc
        stats.accepted_per_round.append(n_acc)

        # Stop at end-of-sequence (it may sit in the middle of the accepted run).
        eos_at = next((j for j, t in enumerate(new_tokens) if t in eos_ids), None)
        if eos_at is not None:
            seq += new_tokens[: eos_at + 1]
            break
        seq += new_tokens

        # 4. ROLLBACK: the newest token has not been fed to either model yet,
        # so a correct cache covers exactly len(seq) - 1 tokens. Anything the
        # caches hold beyond that belongs to rejected drafts: cut it off.
        target.rollback(len(seq) - 1)
        draft.rollback(len(seq) - 1)

    return seq[prompt_len:], stats


@torch.no_grad()
def greedy_generate(model, prompt_ids: list[int], max_new_tokens: int,
                    eos_ids: set[int] | None = None) -> list[int]:
    """Plain one-token-at-a-time greedy decoding (the baseline)."""
    eos_ids = eos_ids or set()
    m = CachedModel(model)
    seq = list(prompt_ids)
    for _ in range(max_new_tokens):
        tok = int(m.feed(seq)[-1].argmax())
        seq.append(tok)
        if tok in eos_ids:
            break
    return seq[len(prompt_ids):]
