"""Training loops: SFT, reward model, offline preference methods, and PPO.

The loops take tensors and callables, not names, so the tests can run them end to end
on a tiny random model without downloading anything.
"""

import copy
import time

import torch

from .losses import (AdaptiveKL, dpo_loss, gae, pair_indices, ppo_policy_loss,
                     ppo_value_loss, preferred_ft_loss, reward_model_loss,
                     unlikelihood_loss)
from .modeling import autocast, release_cache, sample, token_logps


def _step(losses, model, opt, lr, step, warmup, clip=1.0):
    """Backward, clip, and update with linear warmup from 0 to lr.

    losses is one loss, or an iterable of partial losses that add up to it. A generator
    builds and frees one graph at a time, which is gradient accumulation.
    """
    for g in opt.param_groups:
        g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup))
    opt.zero_grad(set_to_none=True)
    for loss in [losses] if torch.is_tensor(losses) else losses:
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    opt.zero_grad(set_to_none=True)  # PPO alternates two models; do not hold both sets of gradients
    release_cache(next(model.parameters()).device)


def _adamw(model, lr, **kw):
    """AdamW, with the fused kernel where the backend has one."""
    fused = next(model.parameters()).device.type in ("cuda", "mps")
    return torch.optim.AdamW(model.parameters(), lr=lr, fused=fused, **kw)


def train_sft(model, blocks, lr, batch, epochs=1, warmup=50, log=print):
    device = next(model.parameters()).device
    opt = _adamw(model, lr)
    gen, step = torch.Generator().manual_seed(0), 0
    for _ in range(epochs):
        for idx in torch.randperm(len(blocks), generator=gen).split(batch):
            x = blocks[idx].to(device)
            with autocast(device):
                logits = model(input_ids=x, use_cache=False).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten())
            _step(loss, model, opt, lr, step, warmup)
            if step % 50 == 0:
                log(f"sft step {step} loss {loss.item():.3f}")
            step += 1
    return model


@torch.no_grad()
def build_preferences(sft, reward_fn, prompts, mask, T, n=4, batch=32, seed=0, log=print):
    """Sample n completions per prompt from the SFT model and score them.

    The SFT log-probabilities are stored too. The reference model never changes, so DPO
    can reuse them and skip a forward pass on every step.
    """
    device = next(sft.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    comps, scores, ref = [], [], []
    for k, i in enumerate(range(0, len(prompts), batch)):
        p = prompts[i:i + batch].to(device).repeat_interleave(n, 0)
        m = mask[i:i + batch].to(device).repeat_interleave(n, 0)
        c = sample(sft, p, m, T, gen)
        comps.append(c.view(-1, n, T).cpu())
        scores.append(reward_fn(p, m, c).view(-1, n).cpu())
        ref.append(token_logps(sft, p, m, c).sum(1).view(-1, n).cpu())
        if k % 20 == 0:
            log(f"preferences {i}/{len(prompts)}")
    return {"prompts": prompts, "mask": mask, "comps": torch.cat(comps),
            "scores": torch.cat(scores), "ref_logps": torch.cat(ref)}


def _group_batch(prefs, idx, device):
    """Flatten K prompts x n completions into one batch, with their pair indices."""
    n, T = prefs["comps"].shape[1:]
    p = prefs["prompts"][idx].to(device).repeat_interleave(n, 0)
    m = prefs["mask"][idx].to(device).repeat_interleave(n, 0)
    c = prefs["comps"][idx].to(device).view(-1, T)
    win, lose = pair_indices(prefs["scores"][idx].to(device))
    return p, m, c, win, lose


def split_preferences(prefs, val_fraction=0.05):
    n_val = max(1, int(len(prefs["prompts"]) * val_fraction))
    return ({k: v[n_val:] for k, v in prefs.items()}, {k: v[:n_val] for k, v in prefs.items()})


@torch.no_grad()
def pair_accuracy(rm, prefs, batch=32):
    device, right, total = next(rm.parameters()).device, 0, 0
    for idx in torch.arange(len(prefs["prompts"])).split(batch):
        p, m, c, win, lose = _group_batch(prefs, idx, device)
        s = rm.score(p, m, c)
        right += (s[win] > s[lose]).sum().item()
        total += len(win)
    return right / total


def train_reward_model(rm, prefs, lr, batch, epochs=3, warmup=50, log=print):
    """Bradley-Terry training; keeps the epoch with the best validation accuracy."""
    device = next(rm.parameters()).device
    train, val = split_preferences(prefs)
    opt = _adamw(rm, lr)
    gen, step, best, history = torch.Generator().manual_seed(0), 0, (-1.0, None), []
    for epoch in range(epochs):
        for idx in torch.randperm(len(train["prompts"]), generator=gen).split(batch):
            p, m, c, win, lose = _group_batch(train, idx, device)
            loss, acc = reward_model_loss(rm.score(p, m, c), win, lose)
            _step(loss, rm, opt, lr, step, warmup)
            if step % 50 == 0:
                log(f"rm step {step} loss {loss.item():.3f} acc {acc.item():.3f}")
            step += 1
        val_acc = pair_accuracy(rm, val)
        history.append(val_acc)
        log(f"rm epoch {epoch} val pair accuracy {val_acc:.3f}")
        if val_acc > best[0]:
            best = (val_acc, {k: v.detach().cpu().clone() for k, v in rm.state_dict().items()})
    rm.load_state_dict(best[1])
    return rm, history


def train_offline(policy, prefs, method, strength, lr, batch, steps, warmup, eval_every,
                  on_eval, seed=0, log=print):
    """DPO, unlikelihood, or preferred-FT on a fixed preference dataset.

    strength is beta for DPO and alpha for unlikelihood. batch counts prompts; every
    prompt brings all of its pairs, so 11 prompts with 4 completions is 66 pairs.
    """
    device = next(policy.parameters()).device
    T = prefs["comps"].shape[-1]
    opt = torch.optim.RMSprop(policy.parameters(), lr=lr)
    gen, order = torch.Generator().manual_seed(seed), []
    t0 = time.time()
    for step in range(steps):
        if not order:
            order = list(torch.randperm(len(prefs["prompts"]), generator=gen).split(batch))
        idx = order.pop()
        p, m, c, win, lose = _group_batch(prefs, idx, device)
        logps = token_logps(policy, p, m, c).sum(1)
        info = {}
        if method == "dpo":
            ref = prefs["ref_logps"][idx].to(device).view(-1)
            loss, acc = dpo_loss(logps, ref, win, lose, strength)
            info["pair_acc"] = acc.item()
        elif method == "unlikelihood":
            loss = unlikelihood_loss(logps, win, lose, strength, T)
        elif method == "preferred_ft":
            loss = preferred_ft_loss(logps, win, T)
        else:
            raise ValueError(method)
        _step(loss, policy, opt, lr, step, warmup)
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            on_eval(step + 1, {"loss": loss.item(), "train_seconds": time.time() - t0, **info})
    return policy


class RunningNorm:
    """Running mean and variance for reward normalization."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def __call__(self, x):
        n, mean = x.numel(), x.mean().item()
        m2 = ((x - mean) ** 2).sum().item()
        total, d = self.n + n, mean - self.mean
        self.m2 += m2 + d * d * self.n * n / total
        self.mean += d * n / total
        self.n = total
        return (x - self.mean) / max((self.m2 / self.n) ** 0.5, 1e-6)


def train_ppo(policy, ref, critic, score_fn, prompts, mask, T, target_kl, lr, critic_lr,
              rollout, minibatch, epochs, steps, warmup, eval_every, on_eval,
              kl_init=0.1, kl_gain=0.5, lam=0.95, seed=0, micro=None, log=print):
    """PPO on: normalized score at the last token, minus a KL penalty at every token.

    score_fn(prompt, mask, comp) -> (B,) is either the learned reward model or the
    ground-truth classifier (PPO-GT). The KL coefficient tracks target_kl.
    micro splits each minibatch to save memory. The gradients are the same.
    """
    device = next(policy.parameters()).device
    opt = _adamw(policy, lr, weight_decay=0.0)
    copt = _adamw(critic, critic_lr, weight_decay=0.0)
    gen, norm, ctl = torch.Generator().manual_seed(seed), RunningNorm(), AdaptiveKL(target_kl, kl_init, kl_gain)
    updates, t0 = 0, time.time()
    for step in range(steps):
        # 1. Roll out the current policy.
        idx = torch.randint(len(prompts), (rollout,), generator=gen)
        P, M = prompts[idx].to(device), mask[idx].to(device)
        old, refs, vals, raw = [], [], [], []
        with torch.no_grad():
            C = torch.cat([sample(policy, p, m, T, gen)
                           for p, m in zip(P.split(4 * minibatch), M.split(4 * minibatch))])
            for p, m, c in zip(P.split(minibatch), M.split(minibatch), C.split(minibatch)):
                old.append(token_logps(policy, p, m, c))
                refs.append(token_logps(ref, p, m, c))
                vals.append(critic.values(p, m, c))
                raw.append(score_fn(p, m, c))
        old, refs, vals, raw = map(torch.cat, (old, refs, vals, raw))
        log_ratio = old - refs

        # 2. Rewards, advantages, returns.
        rewards = -ctl.coef * log_ratio
        rewards[:, -1] += norm(raw)
        adv, returns = gae(rewards, vals, lam=lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # 3. Several passes of clipped updates over the same rollout.
        for _ in range(epochs):
            for b in torch.randperm(rollout, generator=gen).split(minibatch):
                parts, stats = b.to(device).split(micro or minibatch), {"clipped": 0.0, "vloss": 0.0}

                def policy_losses():
                    for j in parts:
                        loss, clipped = ppo_policy_loss(token_logps(policy, P[j], M[j], C[j]), old[j], adv[j])
                        stats["clipped"] += clipped.item() * len(j) / len(b)
                        yield loss * len(j) / len(b)

                def value_losses():
                    for j in parts:
                        loss = ppo_value_loss(critic.values(P[j], M[j], C[j]), vals[j], returns[j])
                        stats["vloss"] += loss.item() * len(j) / len(b)
                        yield loss * len(j) / len(b)

                _step(policy_losses(), policy, opt, lr, updates, warmup)
                _step(value_losses(), critic, copt, critic_lr, updates, warmup)
                updates += 1

        # 4. Move the KL coefficient toward the target.
        kl = log_ratio.sum(1).mean().item()
        coef = ctl.update(kl)
        if step < 3 or step % 10 == 0:
            log(f"ppo step {step} score {raw.mean().item():.3f} kl {kl:.2f} coef {coef:.4f} "
                f"vloss {stats['vloss']:.3f} clipped {stats['clipped']:.2f} [{(time.time() - t0) / 60:.1f} min]")
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            on_eval(step + 1, {"rollout_kl": kl, "kl_coef": coef, "rollout_score": raw.mean().item(),
                               "train_seconds": time.time() - t0})
    return policy


def clone(model):
    return copy.deepcopy(model)


def freeze(model):
    return model.eval().requires_grad_(False)
