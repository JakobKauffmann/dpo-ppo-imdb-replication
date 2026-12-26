"""Runs every loop on a tiny random GPT-2. No downloads."""

import math

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Model

from prefopt import train
from prefopt.data import make_prompts, sft_blocks
from prefopt.evaluate import best_of_n, best_of_n_kl, evaluate
from prefopt.modeling import ScalarModel, disable_dropout, draw, sample, sequence_kl, token_logps

V, T = 40, 6


def cfg():
    return GPT2Config(vocab_size=V, n_positions=32, n_embd=32, n_layer=2, n_head=2)


def reward(prompt, mask, comp):
    """Fraction of completion tokens in the lower half of the vocabulary."""
    return (comp < V // 2).float().mean(1)


@pytest.fixture
def lm():
    torch.manual_seed(0)
    return disable_dropout(GPT2LMHeadModel(cfg()))


@pytest.fixture
def prompts():
    toks = [torch.randint(0, V, (12,)).tolist() for _ in range(64)]
    return make_prompts(toks, 0, 64)


def test_left_padding_does_not_change_logps(lm):
    p, c = torch.tensor([[5, 6, 7]]), torch.randint(0, V, (1, T))
    a = token_logps(lm, p, torch.ones_like(p), c)
    padded, m = torch.tensor([[0, 0, 5, 6, 7]]), torch.tensor([[0, 0, 1, 1, 1]])
    assert torch.allclose(a, token_logps(lm, padded, m, c), atol=1e-5)


def test_token_logps_match_a_plain_forward(lm):
    p, c = torch.randint(0, V, (2, 3)), torch.randint(0, V, (2, T))
    lp = lm(torch.cat([p, c], 1)).logits.log_softmax(-1)
    want = torch.stack([lp[:, 2 + t].gather(1, c[:, t:t + 1]).squeeze(1) for t in range(T)], 1)
    assert torch.allclose(token_logps(lm, p, torch.ones_like(p), c), want, atol=1e-5)


def test_kl_is_zero_for_itself_and_matches_monte_carlo(lm):
    ref = disable_dropout(GPT2LMHeadModel(cfg()))
    p = torch.randint(0, V, (1, 4)).repeat(4000, 1)
    m = torch.ones_like(p)
    c = sample(lm, p, m, T, torch.Generator().manual_seed(0))
    assert sequence_kl(lm, lm, p, m, c).abs().max() < 1e-4
    exact = sequence_kl(lm, ref, p, m, c)
    with torch.no_grad():
        mc = (token_logps(lm, p, m, c) - token_logps(ref, p, m, c)).sum(1)
    assert abs(exact.mean() - mc.mean()) < 4 * mc.std() / math.sqrt(len(mc))


def test_prompts_are_left_padded(prompts):
    ids, mask = prompts
    assert mask.sum(1).min() >= 2 and mask.sum(1).max() <= 8
    assert (mask[:, -1] == 1).all() and (mask.diff(dim=1) >= 0).all()


def test_sft_blocks_drop_short_tails():
    assert sft_blocks([list(range(10)), list(range(3))], 4).shape == (2, 4)


def test_best_of_n():
    true = torch.tensor([[0.1, 0.9, 0.3, 0.2]])
    assert best_of_n(true, true, 4).item() == pytest.approx(0.9)
    assert best_of_n(true, true, 1).item() == pytest.approx(0.375)
    assert best_of_n_kl(1) == 0


def _prefs(lm, prompts):
    return train.build_preferences(train.freeze(train.clone(lm)), reward, *prompts, T, n=4, log=lambda *_: None)


def test_dpo_raises_reward_and_starts_at_the_reference(lm, prompts):
    prefs, ref, seen = _prefs(lm, prompts), train.freeze(train.clone(lm)), []

    def on_eval(step, info):
        seen.append({**evaluate(lm, ref, reward, *prompts, T)[0], **info})

    before = evaluate(lm, ref, reward, *prompts, T)[0]
    assert before["kl"] < 1e-4
    train.train_offline(lm, prefs, "dpo", 0.5, lr=1e-3, batch=16, steps=40, warmup=5, eval_every=40, on_eval=on_eval)
    assert seen[-1]["reward"] > before["reward"] + 0.1 and seen[-1]["kl"] > 0


@pytest.mark.parametrize("method", ["unlikelihood", "preferred_ft"])
def test_other_offline_methods_run(lm, prompts, method):
    seen = []
    train.train_offline(lm, _prefs(lm, prompts), method, 0.1, lr=1e-3, batch=16, steps=4, warmup=1,
                        eval_every=2, on_eval=lambda s, i: seen.append(i["loss"]))
    assert len(seen) == 2 and all(math.isfinite(x) for x in seen)


def test_reward_model_learns_the_ranking(lm, prompts):
    rm = disable_dropout(ScalarModel(GPT2Model(cfg())))
    _, history = train.train_reward_model(rm, _prefs(lm, prompts), lr=3e-3, batch=8, epochs=10, warmup=2,
                                          log=lambda *_: None)
    assert max(history) > 0.7


def test_ppo_raises_reward(lm, prompts):
    ref, critic = train.freeze(train.clone(lm)), disable_dropout(ScalarModel(GPT2Model(cfg())))
    before = evaluate(lm, ref, reward, *prompts, T)[0]["reward"]
    train.train_ppo(lm, ref, critic, reward, *prompts, T, target_kl=3.0, lr=1e-3, critic_lr=1e-3, rollout=64,
                    minibatch=32, epochs=2, steps=25, warmup=2, eval_every=25, on_eval=lambda *_: None,
                    log=lambda *_: None)
    assert evaluate(lm, ref, reward, *prompts, T)[0]["reward"] > before + 0.1


def test_draw_matches_the_distribution():
    probs = torch.tensor([[0.5, 0.0, 0.3, 0.2]]).repeat(40000, 1)
    ids = draw(probs, torch.Generator().manual_seed(0))
    freq = torch.bincount(ids.squeeze(1), minlength=4) / len(ids)
    assert ids.shape == (40000, 1) and freq[1] == 0
    assert torch.allclose(freq, probs[0], atol=0.01)


def test_ppo_micro_batches_give_the_same_update(lm, prompts):
    ref, out = train.freeze(train.clone(lm)), []
    base = disable_dropout(ScalarModel(GPT2Model(cfg())))
    for micro in (None, 8):
        policy, critic = train.clone(lm), train.clone(base)
        train.train_ppo(policy, ref, critic, reward, *prompts, T, target_kl=3.0, lr=1e-3, critic_lr=1e-3, rollout=64,
                        minibatch=32, epochs=1, steps=2, warmup=1, eval_every=9, on_eval=lambda *_: None,
                        micro=micro, log=lambda *_: None)
        out.append(torch.cat([p.detach().flatten() for m in (policy, critic) for p in m.parameters()]))
    start = torch.cat([p.detach().flatten() for m in (lm, base) for p in m.parameters()])
    assert (out[0] - start).abs().max() > 1e-4
    assert torch.allclose(out[0], out[1], atol=1e-4)
