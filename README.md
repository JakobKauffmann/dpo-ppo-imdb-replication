# DPO and PPO on IMDb sentiment, from scratch

A replication of the controlled sentiment experiment in
[Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023),
Figure 2, left. It trains a language model to write positive movie reviews in several ways and
asks the paper's question: **how much reward does each method buy per unit of KL from the
starting model?**

The whole post-training pipeline is here in plain PyTorch, without TRL or another RL library:
supervised fine-tuning, preference data, a Bradley-Terry reward model, PPO with a KL
penalty, and DPO.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JakobKauffmann/dpo-ppo-imdb-replication/blob/main/notebooks/replicate_colab.ipynb)

## Result: PPO came out ahead of DPO

The paper reports that DPO's reward/KL tradeoff "strictly dominates PPO". **This replication does not
reproduce that.** With GPT-2-large, the paper's model, PPO reached higher reward than DPO at every KL
where both have results.

![Reward against KL for GPT-2-large](results/a100_gpt2_large/frontier.png)

Best reward at or below a KL budget, over every evaluation of every run:

| Method | KL ≤ 1 | KL ≤ 2 | KL ≤ 4 | KL ≤ 8 |
|---|---:|---:|---:|---:|
| DPO | 0.814 | 0.825 | 0.924 | 0.975 |
| PPO, learned reward | none | none | 0.962 | 0.998 |
| PPO-GT, true reward | none | none | 0.971 | 0.996 |
| Unlikelihood | 0.800 | 0.824 | 0.824 | 0.824 |
| Preferred-FT | 0.627 | 0.627 | 0.627 | 0.627 |

Final checkpoint of each run:

| Method | Setting | Steps | Reward (95% CI) | KL |
|---|---|---:|---:|---:|
| SFT reference | | | 0.504 ± 0.030 | 0 |
| DPO | β = 0.05 | 2000 | 0.999 ± 0.000 | 24.76 |
| DPO | β = 0.1 | 2000 | 0.993 ± 0.005 | 11.25 |
| DPO | β = 1 | 2000 | 0.814 ± 0.024 | 0.88 |
| DPO | β = 5 | 2000 | 0.625 ± 0.029 | 0.16 |
| PPO, learned reward | target KL = 3 | 150 | 0.949 ± 0.013 | 2.89 |
| PPO, learned reward | target KL = 6 | 150 | 0.990 ± 0.006 | 5.95 |
| PPO, learned reward | target KL = 9 | 150 | 0.999 ± 0.000 | 8.99 |
| PPO, learned reward | target KL = 12 | 150 | 0.999 ± 0.000 | 12.10 |
| PPO-GT, true reward | target KL = 3 | 150 | 0.971 ± 0.010 | 3.07 |
| PPO-GT, true reward | target KL = 6 | 150 | 0.993 ± 0.005 | 6.18 |
| PPO-GT, true reward | target KL = 9 | 150 | 0.999 ± 0.000 | 8.47 |
| PPO-GT, true reward | target KL = 12 | 150 | 0.998 ± 0.002 | 12.51 |
| Unlikelihood | α = 0.05 | 1000 | 0.626 ± 0.029 | 0.16 |
| Unlikelihood | α = 0.1 | 1000 | 0.635 ± 0.029 | 0.19 |
| Unlikelihood | α = 0.5 | 1000 | 0.824 ± 0.023 | 1.22 |
| Unlikelihood | α = 1 | 1000 | 0.978 ± 0.009 | 62.88 |
| Preferred-FT | seed = 0 | 2000 | 0.606 ± 0.030 | 0.18 |
| Preferred-FT | seed = 1 | 2000 | 0.602 ± 0.030 | 0.17 |
| Best of n | n = 2 | | 0.697 ± 0.017 | ≤ 0.19 |
| Best of n | n = 4 | | 0.825 ± 0.016 | ≤ 0.64 |
| Best of n | n = 8 | | 0.908 ± 0.015 | ≤ 1.20 |
| Best of n | n = 16 | | 0.946 ± 0.014 | ≤ 1.84 |

GPT-2-large (774M) on a 40 GB A100. 1024 held-out prompts, 48-token completions, temperature 1, one
training seed. Reward is the classifier's probability that the text is positive. Intervals cover
evaluation prompts only. All 148 evaluations are in `results/a100_gpt2_large/evals.jsonl`.

What this run shows:

- **The gap does not come from picking the best checkpoint.** PPO with target KL 6 ends at reward
  0.990 ± 0.006 and KL 5.95. The nearest DPO evaluations are 0.945 ± 0.014 at KL 5.79 and
  0.961 ± 0.012 at KL 6.32.
- **The learned reward was good enough.** The reward model ranks 87% of held-out pairs correctly, and
  PPO trained on it does about as well as PPO with the true reward.
- **PPO cost far more compute.** A PPO setting took about 105 minutes including evaluation. A DPO
  setting took about 7 minutes of training, estimated from its first 200 steps. PPO also draws 153,600 new completions per setting, and DPO draws none.
- **Best of n is the strongest method at low KL.** With n = 16 it reaches 0.946 at KL ≤ 1.84, where DPO
  has 0.825. It needs 16 samples per output.
- **Unlikelihood is unstable at α = 1.** Reward looks high, but KL grows to 62.88.

### How far to trust the comparison

- One training seed for each DPO and PPO setting. The intervals do not cover seed variation.
- No PPO run ended below KL 2.8, so this says nothing about DPO against PPO at low KL.
- Between KL 1 and 11, the DPO points are intermediate checkpoints of β = 0.05 and 0.1. The sweep is
  the paper's, and it has no β between 0.1 and 1. A finer sweep could improve DPO there.
- The paper does not give every PPO detail. This PPO has an adaptive KL coefficient that tracks its
  target closely, and it may be better tuned than the paper's. I have not tested which difference
  explains the disagreement.
- The DPO runs were evaluated before a change to the token sampler and the PPO runs after it. The
  sampling distribution is the same, but the random draws differ.

### Small local run

The same pipeline with GPT-2 small (124M) on a 16 GB M2 laptop, with fewer prompts and shorter texts.
There the two methods tie: the best reward at KL ≤ 4 is 0.904 for DPO and 0.905 for PPO. See
[the table](results/local_gpt2/table.md) and [the figure](results/local_gpt2/frontier.png).

## The experiment

1. **SFT.** Fine-tune GPT-2 on IMDb reviews. This is the reference policy.
2. **Preferences.** Take review prefixes of 2 to 8 tokens, sample 4 completions each, and rank
   them with a public sentiment classifier. Four completions give 6 pairs. The classifier is the
   ground-truth reward, so every method can be scored exactly.
3. **Train.** Each method starts from the SFT model and is run at several strengths.
4. **Evaluate.** On held-out prompts, plot mean true reward against sequence-level KL from the
   reference. A better method sits higher at the same KL.

| Method | Sees | Strength |
|---|---|---|
| DPO | preference pairs | β |
| PPO | a reward model learned from the same pairs | target KL |
| PPO-GT | the true reward | target KL |
| Unlikelihood | preference pairs | α |
| Preferred-FT | winners only | seed |
| Best of n | the learned reward, at sampling time | n |

## Where to look

| File | What |
|---|---|
| `prefopt/losses.py` | DPO, reward model, GAE, PPO losses, KL controller |
| `prefopt/modeling.py` | Sampling, log-probabilities, exact per-step KL, value and reward heads |
| `prefopt/train.py` | The training loops. `train_ppo` is the full RL loop |
| `prefopt/evaluate.py` | Reward and KL on held-out prompts, best of n |
| `prefopt/cli.py` | Stages, sweeps, and resuming |
| `tests/` | Losses against hand computations, and every loop on a tiny model |

[OVERVIEW.md](OVERVIEW.md) explains the method and the design choices.

## Run it

```bash
pip install -r requirements.txt
python -m pytest
python -m prefopt.cli all --config configs/local_gpt2.yaml --out runs/local
python -m prefopt.plot --run runs/local --out results/local_gpt2
```

The GPT-2-large configuration is `configs/a100_gpt2_large.yaml`. There are smaller ones for an L4
(`l4_gpt2_medium.yaml`) and a T4 (`t4_gpt2.yaml`). The Colab notebook picks one from the GPU it is
given, runs it stage by stage, and saves to Google Drive. Finished stages are skipped when it is rerun.

## Differences from the paper

- The paper does not state the completion length, SFT and reward model optimizer settings, PPO
  learning rate, or number of evaluation prompts. Those values are my choices, and the comments
  in `configs/a100_gpt2_large.yaml` mark which values come from the paper.
- DPO batches hold whole prompts, 11 prompts with 6 pairs each, so 66 pairs instead of 64.
- PPO uses a separate critic and an adaptive KL coefficient (Ziegler et al., 2019).
- Best of n is my addition to this plot. Its KL is the analytic value `log n - (n - 1)/n`, which
  is an upper bound here.
- The local configuration also changes the model, text length, number of prompts, learning rates,
  sweep, and step counts. It checks the pipeline and is not a replication at the paper's scale.

## Data and models

- [IMDb reviews](https://huggingface.co/datasets/stanfordnlp/imdb) (Maas et al., 2011), downloaded
  at run time. No review data or weights are stored in this repo.
- [GPT-2](https://huggingface.co/openai-community/gpt2) and
  [siebert/sentiment-roberta-large-english](https://huggingface.co/siebert/sentiment-roberta-large-english)
  (Hartmann et al.), also downloaded at run time.

The code is under the MIT license. The method and the experiment design are the DPO authors' work.
