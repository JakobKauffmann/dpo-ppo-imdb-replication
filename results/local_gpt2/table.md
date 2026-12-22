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

Best reward at or below a KL budget, over every evaluation of every run:

| Method | KL ≤ 1 | KL ≤ 2 | KL ≤ 4 | KL ≤ 8 |
|---|---:|---:|---:|---:|
| DPO | 0.725 | 0.812 | 0.904 | 0.949 |
| PPO, learned reward | none | none | 0.905 | 0.952 |
| PPO-GT, true reward | none | 0.768 | 0.896 | 0.944 |
| Preferred-FT | 0.627 | 0.627 | 0.627 | 0.627 |
