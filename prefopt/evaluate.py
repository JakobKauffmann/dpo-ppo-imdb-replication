"""One point on the reward-KL plane: sample, score with the true reward, measure KL."""

import math

import torch

from .modeling import sample, sequence_kl


@torch.no_grad()
def evaluate(policy, ref, reward_fn, prompts, mask, T, batch=64, seed=1234):
    """Every policy sees the same held-out prompts and the same sampling seed."""
    was_training = policy.training
    policy.eval()
    gen = torch.Generator().manual_seed(seed)
    device = next(policy.parameters()).device
    rewards, kls, comps = [], [], []
    for i in range(0, len(prompts), batch):
        p, m = prompts[i:i + batch].to(device), mask[i:i + batch].to(device)
        c = sample(policy, p, m, T, gen)
        rewards.append(reward_fn(p, m, c).cpu())
        # Full distributions over the vocabulary are large, so measure KL in small chunks.
        kls += [sequence_kl(policy, ref, *x).cpu() for x in zip(p.split(32), m.split(32), c.split(32))]
        comps.append(c.cpu())
    policy.train(was_training)
    r, k = torch.cat(rewards), torch.cat(kls)
    se = lambda x: (x.std() / math.sqrt(len(x))).item()
    return {"reward": r.mean().item(), "reward_se": se(r),
            "kl": k.mean().item(), "kl_se": se(k), "n": len(r)}, torch.cat(comps)


def best_of_n_kl(n):
    """KL(best-of-n || base) = log n - (n - 1)/n when no two scores tie.

    Ties only lower the true value, so this is an upper bound for a discrete policy.
    """
    return math.log(n) - (n - 1) / n


def best_of_n(true, proxy, n):
    """Expected true reward when picking the best of n by a proxy score.

    true, proxy: (B, M) for M samples per prompt, M divisible by n.
    """
    B, M = true.shape
    t, p = true.view(B, M // n, n), proxy.view(B, M // n, n)
    return t.gather(-1, p.argmax(-1, keepdim=True)).squeeze(-1).mean(1)
