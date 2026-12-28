# Progress

## 2026-12-22

- Built the pipeline: SFT, preference pairs, reward model, DPO, PPO, PPO-GT, unlikelihood,
  preferred-FT, best of n. 22 tests pass.
- Local GPT-2 small run finished. DPO and PPO frontiers overlap. See the README.
- On the 16 GB Mac the MPS cache grew until the machine swapped. The cache is now released after
  every optimizer step. The DPO runs finished before that change, the PPO runs after it.

## 2026-12-26

- GPT-2-large on a 40 GB A100: SFT, preferences, reward model (0.870 held-out pair accuracy), best of n,
  DPO, unlikelihood, and preferred-FT finished. 1024 held-out prompts, one seed for DPO.
- DPO at the final step: beta 0.05 gives reward 0.999 at KL 24.76, 0.1 gives 0.993 at 11.25, 1 gives
  0.814 at 0.88, 5 gives 0.625 at 0.16. The SFT reference scores 0.504. Unlikelihood with alpha 1
  drifts to KL 62.88.
- PPO and PPO-GT ran out of memory on their updates. Each minibatch of 64 is now split into 16s with
  accumulated gradients, and gradients are freed after each update. A test checks that the update is the
  same. Not yet run on the A100.
- Token sampling used `torch.multinomial` on the CPU, and each evaluation took about 106 seconds. It now
  inverts the CDF. The distribution is the same but the random draws differ, so the finished runs above
  and the PPO runs use different evaluation draws. The local SFT model scored 0.525 before and 0.496
  after, within the intervals.

## 2026-12-27

- PPO and PPO-GT finished on the A100 with the memory fix, about 105 minutes per setting. The
  GPT-2-large run is complete.
- PPO is ahead of DPO where both have results (best reward at KL <= 4: 0.962 against 0.924). The paper
  reports the opposite. See the README for the caveats.

## Next

- Repeat DPO and PPO over 3 seeds, and add β between 0.1 and 1, to test whether the gap holds.
