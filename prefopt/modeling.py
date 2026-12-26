"""Sampling, log-probabilities, KL, and scalar heads for GPT-2 style models.

Conventions used everywhere:
  prompt  (B, P) left-padded ids, with mask (B, P)
  comp    (B, T) completions of fixed length T, never padded

Every completion has exactly T tokens and the end-of-text token has no special meaning,
so log-probabilities, KL, rewards, and returns never need a completion mask.
"""

import contextlib

import torch
from torch import nn


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def release_cache(device):
    """Return cached blocks to the system. On a 16 GB Mac the MPS cache otherwise grows
    until the machine swaps, and steps become several times slower."""
    if device.type == "mps":
        torch.mps.empty_cache()


def autocast(device):
    """bf16 on CUDA cards that support it. Weights stay in fp32 for small learning rates."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def disable_dropout(model):
    """Dropout makes log-ratios noisy and pi differ from pi_ref at step 0."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    return model


def join(prompt, mask, comp):
    ids = torch.cat([prompt, comp], dim=1)
    full = torch.cat([mask, torch.ones_like(comp)], dim=1)
    pos = (full.cumsum(1) - 1).clamp(min=0)
    return ids, full, pos


def completion_logits(model, prompt, mask, comp):
    """The logits that predict each completion token, (B, T, V) in fp32."""
    ids, full, pos = join(prompt, mask, comp)
    T = comp.shape[1]
    with autocast(ids.device):
        logits = model(input_ids=ids, attention_mask=full, position_ids=pos,
                       use_cache=False, logits_to_keep=T + 1).logits
    # The logit at position k predicts token k + 1, so drop the last one.
    return logits[:, :-1].float()


def completion_logprobs(model, prompt, mask, comp):
    """Full log-distributions over the vocabulary at each completion step, (B, T, V)."""
    return completion_logits(model, prompt, mask, comp).log_softmax(-1)


def token_logps(model, prompt, mask, comp):
    """Log-probability of each sampled completion token, (B, T)."""
    logits = completion_logits(model, prompt, mask, comp)
    # Same as log_softmax then gather, without materializing the full distribution.
    return logits.gather(-1, comp.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)


def draw(probs, generator=None):
    """One token per row by inverting the CDF, (B, V) -> (B, 1).

    Only the uniform numbers come from the CPU, so a seed gives the same stream on every
    backend. torch.multinomial on the CPU draws one number per vocabulary entry instead,
    which took most of the evaluation time.
    """
    if probs.device.type != "mps":  # MPS has no fp64
        probs = probs.double()
    u = torch.rand(len(probs), 1, generator=generator, dtype=torch.float64).to(probs.dtype).to(probs.device)
    cdf = probs.cumsum(-1)
    return torch.searchsorted(cdf, u * cdf[:, -1:], right=True).clamp(max=probs.shape[-1] - 1)


@torch.no_grad()
def sample(model, prompt, mask, T, generator=None):
    """Ancestral sampling at temperature 1 with a key-value cache.

    Temperature must stay at 1: KL and PPO ratios are defined for the policy itself,
    not for a sharpened copy of it.
    """
    full, past, out = mask, None, []
    ids, pos = prompt, (mask.cumsum(1) - 1).clamp(min=0)
    for _ in range(T):
        with autocast(prompt.device):
            r = model(input_ids=ids, attention_mask=full, position_ids=pos,
                      past_key_values=past, use_cache=True, logits_to_keep=1)
        past = r.past_key_values
        probs = r.logits[:, -1].float().softmax(-1)
        ids = draw(probs, generator)
        out.append(ids)
        full = torch.cat([full, torch.ones_like(ids)], dim=1)
        pos = pos[:, -1:] + 1
    return torch.cat(out, dim=1)


@torch.no_grad()
def sequence_kl(policy, ref, prompt, mask, comp):
    """Sum over timesteps of KL(pi || pi_ref), as in footnote 3 of the DPO paper.

    Each per-step KL is computed exactly over the vocabulary, on states visited by the
    policy. That has far lower variance than averaging log pi - log pi_ref.
    comp must have been sampled from the policy.
    """
    lp = completion_logprobs(policy, prompt, mask, comp)
    lq = completion_logprobs(ref, prompt, mask, comp)
    return (lp.exp() * (lp - lq)).sum(-1).sum(-1)


class ScalarModel(nn.Module):
    """Transformer body with a linear head. Used as reward model and as PPO critic."""

    def __init__(self, body):
        super().__init__()
        self.body = body
        self.head = nn.Linear(body.config.hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _hidden(self, prompt, mask, comp):
        ids, full, pos = join(prompt, mask, comp)
        with autocast(ids.device):
            return self.body(input_ids=ids, attention_mask=full, position_ids=pos,
                             use_cache=False).last_hidden_state.float()

    def score(self, prompt, mask, comp):
        """One scalar per sequence, read at the final token. (B,)"""
        return self.head(self._hidden(prompt, mask, comp)[:, -1]).squeeze(-1)

    def values(self, prompt, mask, comp):
        """V(state before token t) for each completion step. (B, T)"""
        h = self._hidden(prompt, mask, comp)[:, prompt.shape[1] - 1:-1]
        return self.head(h).squeeze(-1)
