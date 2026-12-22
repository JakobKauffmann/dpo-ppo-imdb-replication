import math

import torch

from prefopt.losses import (AdaptiveKL, dpo_loss, gae, pair_indices, ppo_policy_loss,
                            reward_model_loss)


def test_four_completions_give_six_ordered_pairs():
    s = torch.tensor([[0.1, 0.9, 0.4, 0.7], [0.8, 0.2, 0.3, 0.5]])
    win, lose = pair_indices(s)
    assert len(win) == 12
    assert (s.flatten()[win] > s.flatten()[lose]).all()
    assert (win // 4 == lose // 4).all()  # never pairs across prompts


def test_ties_are_dropped():
    win, _ = pair_indices(torch.tensor([[0.5, 0.5, 0.9]]))
    assert len(win) == 2


def test_dpo_loss_is_log2_at_the_reference():
    lp = torch.randn(4)
    loss, _ = dpo_loss(lp, lp, torch.tensor([0, 1]), torch.tensor([2, 3]), beta=0.1)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)


def test_dpo_matches_hand_computation():
    # margin = 0.5 * ((-10 + 12) - (-9 + 8)) = 1.5
    loss, acc = dpo_loss(torch.tensor([-10.0, -9.0]), torch.tensor([-12.0, -8.0]),
                         torch.tensor([0]), torch.tensor([1]), beta=0.5)
    assert math.isclose(loss.item(), math.log(1 + math.exp(-1.5)), rel_tol=1e-6)
    assert acc == 1


def test_dpo_gradient_raises_winner_and_lowers_loser():
    pi = torch.zeros(2, requires_grad=True)
    dpo_loss(pi, torch.zeros(2), torch.tensor([0]), torch.tensor([1]), beta=1.0)[0].backward()
    assert pi.grad[0] < 0 < pi.grad[1]


def test_dpo_recovers_the_optimal_policy():
    """On a bandit whose labels follow Bradley-Terry with reward r, minimizing DPO must
    reach pi* proportional to pi_ref * exp(r / beta), the KL-regularized optimum."""
    beta, r = 0.5, torch.tensor([0.0, 0.4, 1.0])
    ref = torch.tensor([0.5, 0.3, 0.2]).log()
    theta = ref.clone().requires_grad_()
    opt = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")
    i, j = torch.triu_indices(3, 3, 1)
    p = torch.sigmoid(r[i] - r[j])

    def closure():
        opt.zero_grad()
        h = beta * (theta.log_softmax(0) - ref)
        m = h[i] - h[j]
        loss = -(p * torch.nn.functional.logsigmoid(m) + (1 - p) * torch.nn.functional.logsigmoid(-m)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    assert torch.allclose(theta.softmax(0), (ref + r / beta).softmax(0), atol=1e-3)


def test_gae_with_lambda_one_is_monte_carlo():
    r, v = torch.randn(3, 5), torch.randn(3, 5)
    adv, ret = gae(r, v, gamma=1.0, lam=1.0)
    togo = r.flip(1).cumsum(1).flip(1)
    assert torch.allclose(ret, togo, atol=1e-5)
    assert torch.allclose(adv, togo - v, atol=1e-5)


def test_gae_with_lambda_zero_is_one_step_td():
    r, v = torch.randn(2, 4), torch.randn(2, 4)
    adv, _ = gae(r, v, gamma=1.0, lam=0.0)
    nxt = torch.cat([v[:, 1:], torch.zeros(2, 1)], 1)
    assert torch.allclose(adv, r + nxt - v, atol=1e-6)


def test_ppo_stops_pushing_past_the_clip():
    lp = torch.tensor([[math.log(1.5)]], requires_grad=True)
    ppo_policy_loss(lp, torch.zeros(1, 1), torch.ones(1, 1), clip=0.2)[0].backward()
    assert lp.grad.item() == 0  # already 50% more likely, no reason to go further
    lp = torch.tensor([[math.log(1.5)]], requires_grad=True)
    ppo_policy_loss(lp, torch.zeros(1, 1), -torch.ones(1, 1), clip=0.2)[0].backward()
    assert lp.grad.item() > 0  # a bad action can still be pulled back


def test_kl_controller_direction():
    c = AdaptiveKL(target=5, init=1.0)
    assert c.update(10) > 1.0
    c = AdaptiveKL(target=5, init=1.0)
    assert c.update(1) < 1.0


def test_reward_loss_prefers_correct_order():
    w, l = torch.tensor([0]), torch.tensor([1])
    assert reward_model_loss(torch.tensor([2.0, 0.0]), w, l)[0] < reward_model_loss(torch.tensor([0.0, 2.0]), w, l)[0]
