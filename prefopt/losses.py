"""The objectives. Pure functions on tensors, so each one can be tested by hand."""

import torch
import torch.nn.functional as F


def pair_indices(scores):
    """All (winner, loser) index pairs within each prompt's group of completions.

    scores: (K, n), ground-truth reward of n completions for each of K prompts.
    Returns two 1-D index tensors into the flattened (K * n,) batch. With n = 4 and no
    ties this gives the paper's 6 pairs per prompt. Exact ties carry no preference and
    are dropped.
    """
    K, n = scores.shape
    i, j = torch.triu_indices(n, n, offset=1, device=scores.device)
    si, sj = scores[:, i], scores[:, j]
    base = torch.arange(K, device=scores.device).unsqueeze(1) * n
    win = torch.where(si > sj, i, j) + base
    lose = torch.where(si > sj, j, i) + base
    keep = si != sj
    return win[keep], lose[keep]


def dpo_loss(pi_logps, ref_logps, win, lose, beta):
    """DPO, equation 7 of Rafailov et al. (2023).

    pi_logps, ref_logps: (B,) summed completion log-probabilities.
    The implicit reward is beta * (log pi - log pi_ref), and the loss is Bradley-Terry
    on the difference of implicit rewards.
    """
    implicit = beta * (pi_logps - ref_logps)
    margin = implicit[win] - implicit[lose]
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean()


def preferred_ft_loss(pi_logps, win, length):
    """Plain supervised fine-tuning on the preferred completions, per token."""
    return -pi_logps[win].mean() / length


def unlikelihood_loss(pi_logps, win, lose, alpha, length):
    """Raise the winner's likelihood, lower the loser's with weight alpha, per token."""
    return (-pi_logps[win].mean() + alpha * pi_logps[lose].mean()) / length


def reward_model_loss(scores, win, lose):
    """Bradley-Terry loss for a learned scalar reward."""
    margin = scores[win] - scores[lose]
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean()


def gae(rewards, values, gamma=1.0, lam=0.95):
    """Generalized advantage estimation for fixed-length episodes that end at T.

    rewards, values: (B, T). values[:, t] is V(state before token t).
    Returns (advantages, returns).
    """
    T = rewards.shape[1]
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(T)):
        next_value = values[:, t + 1] if t + 1 < T else 0.0
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        running = delta + gamma * lam * running
        adv[:, t] = running
    return adv, adv + values


def ppo_policy_loss(logps, old_logps, adv, clip=0.2):
    """Clipped surrogate objective. All inputs (B, T)."""
    ratio = (logps - old_logps).exp()
    loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    return loss, ((ratio - 1).abs() > clip).float().mean()


def ppo_value_loss(values, old_values, returns, clip=0.2):
    """Value regression, clipped so the critic cannot move far in one update."""
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    return 0.5 * torch.max((values - returns) ** 2, (clipped - returns) ** 2).mean()


class AdaptiveKL:
    """Proportional controller on the KL penalty (Ziegler et al., 2019).

    Raises the coefficient when measured KL is above target and lowers it when below.
    """

    def __init__(self, target, init=0.1, gain=0.5):
        self.target, self.coef, self.gain = target, init, gain

    def update(self, kl):
        error = max(-0.2, min(0.2, kl / self.target - 1.0))
        self.coef *= 1.0 + self.gain * error
        return self.coef
