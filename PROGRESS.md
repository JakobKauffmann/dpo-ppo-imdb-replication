# Progress

## 2026-12-22

- Built the pipeline: SFT, preference pairs, reward model, DPO, PPO, PPO-GT, unlikelihood,
  preferred-FT, best of n. 22 tests pass.
- Local GPT-2 small run finished. DPO and PPO frontiers overlap. See the README.
- On the 16 GB Mac the MPS cache grew until the machine swapped. The cache is now released after
  every optimizer step. The DPO runs finished before that change, the PPO runs after it.

## Next

- Run `notebooks/replicate_colab.ipynb` on an A100 with `configs/a100_gpt2_large.yaml`. Memory use and
  run time at that size are not measured yet.
- Add the GPT-2-large results to the README.
- Repeat DPO and PPO over 3 seeds if compute allows.
