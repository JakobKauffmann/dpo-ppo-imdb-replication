# Overview

## One objective, two routes

RLHF and DPO maximize the same thing: expected reward minus β times the KL from a reference
model. Its solution is known in closed form:

    pi*(y | x)  is proportional to  pi_ref(y | x) * exp(r(x, y) / β)

**PPO** gets there by search. It fits a reward model to the preferences, samples from the policy,
scores the samples, and follows the policy gradient. It needs four networks: policy, reference,
reward model, and critic.

**DPO** solves the equation for r instead. Up to a term that depends only on the prompt,
`r = β * (log pi - log pi_ref)`. That term cancels when two completions of one prompt are compared,
so the policy can be plugged straight into the Bradley-Terry loss:

    loss = -log sigmoid( β * [log pi(y_w)/pi_ref(y_w)  -  log pi(y_l)/pi_ref(y_l)] )

No sampling during training, no reward model, no critic. `test_dpo_recovers_the_optimal_policy`
checks the claim on a three-action bandit: minimizing this loss lands on the closed-form optimum.

## The PPO loop

1. Sample completions from the current policy.
2. Score each one, normalize the scores by a running mean and standard deviation, and put the
   score on the last token. Every token also pays `kl_coef * (log pi - log pi_ref)`.
3. Compute advantages with GAE (γ = 1, λ = 0.95) from the critic's values.
4. Take a few passes of clipped updates on policy and critic.
5. Raise the KL coefficient if measured KL is above target, and lower it if below.

## Choices worth explaining

- **KL is exact per step.** Averaging `log pi - log pi_ref` over samples is unbiased but noisy.
  Here each step's KL is summed over the whole vocabulary, on states the policy visits, then
  summed over time.
- **Completions have a fixed length.** The end-of-text token is treated as an ordinary token, so
  no loss, return, or KL needs a completion mask. Prompts are left-padded.
- **Dropout is off.** Otherwise the policy and the reference disagree at step 0, and small
  log-ratios drown in noise.
- **Reference log-probabilities are computed once.** The reference never changes, so DPO needs one
  forward pass per step, not two.
- **The same prompts and sampling seed evaluate every policy.** One exception: in the GPT-2-large run
  the sampler changed before the PPO stages, so their random draws differ from the DPO runs.

## Limits

- The reward is a sentiment classifier, so this measures how well each method optimizes a known
  target. It says nothing about human preferences.
- The confidence intervals cover evaluation prompts only. They do not cover variation between
  training seeds.
- PPO has more settings to tune than DPO. Any gap between them here is evidence about
  these implementations and budgets, not about the methods in general.

## References

- Rafailov et al., 2023. Direct Preference Optimization. arXiv:2305.18290
- Schulman et al., 2017. Proximal Policy Optimization Algorithms. arXiv:1707.06347
- Ziegler et al., 2019. Fine-Tuning Language Models from Human Preferences. arXiv:1909.08593
