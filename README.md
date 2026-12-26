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

## Status and results

**Only the small local run is done.** It uses GPT-2 small (124M) on a 16 GB M2 laptop. The run at the
paper's scale, GPT-2-large on a Colab A100, is in progress. Its PPO stages are not finished, so this
repo does not yet confirm or contradict the paper's result.

![Reward against KL for the local run](results/local_gpt2/frontier.png)

| Method | Setting | Steps | Reward (95% CI) | KL |
|---|---|---:|---:|---:|
| SFT reference | | | 0.525 ± 0.061 | 0 |
| DPO | β = 0.1 | 300 | 0.949 ± 0.026 | 6.26 |
| DPO | β = 1 | 300 | 0.725 ± 0.054 | 0.80 |
| PPO, learned reward | target KL = 3 | 40 | 0.905 ± 0.035 | 3.17 |
| PPO, learned reward | target KL = 9 | 40 | 0.974 ± 0.019 | 8.91 |
| PPO-GT, true reward | target KL = 3 | 40 | 0.875 ± 0.040 | 2.74 |
| PPO-GT, true reward | target KL = 9 | 40 | 0.972 ± 0.020 | 10.61 |
| Preferred-FT | seed = 0 | 300 | 0.601 ± 0.060 | 0.24 |
| Best of n | n = 2 | | 0.646 ± 0.031 | ≤ 0.19 |
| Best of n | n = 4 | | 0.762 ± 0.034 | ≤ 0.64 |
| Best of n | n = 8 | | 0.833 ± 0.035 | ≤ 1.20 |
| Best of n | n = 16 | | 0.912 ± 0.034 | ≤ 1.84 |

Final checkpoint of each run. 256 held-out prompts, 24-token completions, temperature 1, one training
seed. Reward is the classifier's probability that the text is positive. Intervals cover evaluation
prompts only. Every evaluation is in `results/local_gpt2/evals.jsonl`.

What this run shows:

- **DPO and PPO both work.** Each moves true reward from 0.52 to about 0.95 or higher.
- **DPO is not ahead of PPO here.** The paper reports that DPO's frontier strictly dominates PPO's.
  In this run the two overlap: the best reward at KL ≤ 4 is 0.904 for DPO, 0.905 for PPO, and
  0.896 for PPO with the true reward, all within the intervals.
- **β does what the theory says.** β = 0.1 ends at KL 6.26 and β = 1 at KL 0.80.
- **Best of n is strong at low KL.** With n = 16 it reaches 0.912 at KL ≤ 1.84, where DPO has 0.812.
  It pays for that with 16 samples per output.
- **The learned reward model is imperfect.** It ranks 76% of held-out pairs correctly, and PPO trained
  on it still reaches about the same true reward as PPO-GT.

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
